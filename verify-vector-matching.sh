#!/usr/bin/env bash
# Usage: bash run.sh /path/to/full/greptimedb/checkout [revised-union_distinct_on.rs]
# The benchmark uses HEAD's Cargo.lock and dependencies. Only the selected
# operator source comes from the working tree. No changes are pushed or committed.
set -euo pipefail

repo=$(git -C "${1:-.}" rev-parse --show-toplevel)
file=src/promql/src/extension_plan/union_distinct_on.rs
candidate=${2:-"$repo/$file"}
baseline=82ba0eaa7d17ce726e4070de5c17505e1b8a8ef4
expected_blob=90d9dda637e00c9169849602a408ccd4004e8cca
profile=${BENCH_PROFILE:-release}
if ! grep -q 'new_group_values' "$candidate"; then
    echo "The selected source does not contain the GroupValues revision." >&2
    exit 1
fi
if ! git -C "$repo" cat-file -e "$baseline:$file" 2>/dev/null; then
    git -C "$repo" fetch --no-tags --depth=1 https://github.com/GreptimeTeam/greptimedb.git "$baseline"
fi
test "$(git -C "$repo" rev-parse "$baseline:$file")" = "$expected_blob"
python3 - "$repo" "$baseline:$file" "$0" <<'CHECK_MAIN'
import pathlib, subprocess, sys
repo, path, script = sys.argv[1:]
main = subprocess.check_output(["git", "-C", repo, "show", path], text=True)
bench = pathlib.Path(script).read_text()
code = main[main.index("    fn hash_batch("):main.index("    fn filter_rhs_batch(")]
assert "".join(code.split()) in "".join(bench.split())
for statement in ("self.lhs_signatures.extend(self.hashes.iter().copied());", "FixedState::with_seed(0)"):
    assert statement in main and statement in bench.split("mod pr11268_bench {", 1)[1]
CHECK_MAIN
target=${CARGO_TARGET_DIR:-"$repo/target"}
case "$target" in
    /*) ;;
    *) target="$PWD/$target" ;;
esac
tmpdir=$(mktemp -d "${TMPDIR:-/tmp}/promql-11268.XXXXXXXX")
work="$tmpdir/source"
cleanup() {
    if [[ -e "$work/.git" ]]; then
        git -C "$repo" worktree remove --force "$work"
    fi
    rm -f "$tmpdir/output"
    rmdir "$tmpdir"
}
trap cleanup EXIT
git -C "$repo" worktree add --quiet --detach "$work" HEAD
cp "$candidate" "$work/$file"
echo "Baseline GreptimeTeam/greptimedb main $baseline, operator blob $expected_blob"
echo "Candidate checkout $(git -C "$repo" rev-parse HEAD), operator blob $(git hash-object "$candidate")"
cat >> "$work/$file" <<'RUST'

#[cfg(test)]
mod pr11268_bench {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::hint::black_box;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::time::Instant;

    use ahash::HashSet;
    use datafusion::arrow::array::{ArrayRef, StringArray, TimestampMillisecondArray};
    use datafusion::arrow::datatypes::{DataType, Field, Schema, TimeUnit};
    use datafusion::arrow::record_batch::RecordBatch;
    use datafusion::common::hash_utils::RandomState as FixedState;
    use datafusion::error::Result as DataFusionResult;
    use datafusion::execution::context::TaskContext;
    use datafusion::physical_plan::hash_utils;

    use super::MatchKeys;

    const SERIES: usize = 5_000;
    const STEPS: usize = 240;
    const LABELS: usize = 8;
    const RUNS: usize = 7;

    // Only count frees during a separate, untimed drop of the populated keys.
    // This measures live Rust heap bytes owned by the set plus its scratch
    // buffers, excluding inputs, reservations, transient allocations and RSS.
    #[global_allocator]
    static ALLOC: Meter = Meter;
    static TRACK: AtomicBool = AtomicBool::new(false);
    static FREED: AtomicUsize = AtomicUsize::new(0);
    struct Meter;

    // SAFETY: every operation forwards the same pointer, size and alignment
    // to System. The counters perform no allocations.
    unsafe impl GlobalAlloc for Meter {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            unsafe { System.alloc(layout) }
        }

        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            unsafe { System.alloc_zeroed(layout) }
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            if TRACK.load(Ordering::Relaxed) {
                FREED.fetch_add(layout.size(), Ordering::Relaxed);
            }
            unsafe { System.dealloc(ptr, layout) }
        }

        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
            unsafe { System.realloc(ptr, layout, size) }
        }
    }

    fn bytes_on_drop<T>(keys: T) -> usize {
        FREED.store(0, Ordering::Relaxed);
        TRACK.store(true, Ordering::SeqCst);
        drop(black_box(keys));
        TRACK.store(false, Ordering::SeqCst);
        FREED.load(Ordering::Relaxed)
    }

    // Retain only main's four matching fields. hash_batch and the left-side
    // set extension below come directly from main's UnionDistinctOnStream.
    struct MainKeys {
        compare_keys: Vec<usize>,
        random_state: FixedState,
        lhs_signatures: HashSet<u64>,
        hashes: Vec<u64>,
    }

    impl MainKeys {
        fn hash_batch(&mut self, batch: &RecordBatch) -> DataFusionResult<()> {
            let arrays = self
                .compare_keys
                .iter()
                .map(|index| batch.column(*index).clone())
                .collect::<Vec<_>>();
            self.hashes.clear();
            self.hashes.resize(batch.num_rows(), 0);
            hash_utils::create_hashes(&arrays, &self.random_state, &mut self.hashes)?;
            Ok(())
        }

        fn insert_lhs(&mut self, batch: &RecordBatch) {
            self.hash_batch(batch).unwrap();
            self.lhs_signatures.extend(self.hashes.iter().copied());
        }
    }

    fn input() -> Vec<RecordBatch> {
        let mut fields = vec![Field::new(
            "ts",
            DataType::Timestamp(TimeUnit::Millisecond, None),
            false,
        )];
        let mut labels: Vec<ArrayRef> = Vec::new();
        for column in 0..LABELS {
            fields.push(Field::new(format!("l{column}"), DataType::Utf8, false));
            let values = (0..SERIES).map(|row| format!("label{column:02}-series{row:06}"));
            labels.push(Arc::new(StringArray::from_iter_values(values)));
        }
        let schema = Arc::new(Schema::new(fields));
        (0..STEPS)
            .map(|step| {
                let mut cols: Vec<ArrayRef> = vec![Arc::new(TimestampMillisecondArray::from(
                    vec![step as i64 * 15_000; SERIES],
                ))];
                cols.extend(labels.iter().cloned());
                RecordBatch::try_new(schema.clone(), cols).unwrap()
            })
            .collect()
    }

    fn main_keys(batches: &[RecordBatch]) -> MainKeys {
        let mut compare_keys = (1..=LABELS).collect::<Vec<_>>();
        compare_keys.push(0);
        let mut keys = MainKeys {
            compare_keys,
            random_state: FixedState::with_seed(0),
            lhs_signatures: HashSet::default(),
            hashes: Vec::new(),
        };
        for batch in batches {
            keys.insert_lhs(batch);
        }
        keys
    }

    fn candidate_keys(batches: &[RecordBatch], ctx: &TaskContext) -> MatchKeys {
        let mut keys = MatchKeys::try_new(
            (1..=LABELS).collect(),
            0,
            &batches[0].schema(),
            ctx,
        )
        .unwrap();
        for batch in batches {
            keys.insert_lhs(batch).unwrap();
        }
        keys
    }

    fn median(mut values: [usize; RUNS]) -> usize {
        values.sort_unstable();
        values[RUNS / 2]
    }

    #[test]
    #[ignore]
    fn compare_vector_or_build_11268() {
        let batches = input();
        let ctx = TaskContext::default();
        let mut times = [[0; RUNS]; 2];
        let mut bytes = [[0; RUNS]; 2];
        assert_eq!(ctx.memory_pool().reserved(), 0);
        for run in 0..=RUNS {
            // First pair is warmup. Alternate order across the timed pairs.
            for side in [run % 2, 1 - run % 2] {
                let us = if side == 0 {
                    let start = Instant::now();
                    let keys = black_box(main_keys(black_box(&batches)));
                    let us = start.elapsed().as_micros() as usize;
                    assert_eq!(keys.lhs_signatures.len(), SERIES * STEPS);
                    us
                } else {
                    let start = Instant::now();
                    let keys = black_box(candidate_keys(black_box(&batches), &ctx));
                    let us = start.elapsed().as_micros() as usize;
                    assert_eq!(keys.lhs.len(), SERIES * STEPS);
                    assert_eq!(keys.labels.as_ref().unwrap().len(), SERIES);
                    us
                };
                assert_eq!(ctx.memory_pool().reserved(), 0);
                if run != 0 {
                    times[side][run - 1] = us;
                }
            }
        }
        for run in 0..RUNS {
            bytes[0][run] = bytes_on_drop(main_keys(&batches));
            let keys = candidate_keys(&batches, &ctx);
            let reservation = keys.reservation.size();
            assert_eq!(ctx.memory_pool().reserved(), reservation);
            bytes[1][run] = bytes_on_drop(keys);
            assert_eq!(ctx.memory_pool().reserved(), 0);
            println!(
                "run={} main_us={} candidate_us={} main_heap={} candidate_heap={} candidate_pool={}",
                run + 1, times[0][run], times[1][run], bytes[0][run], bytes[1][run], reservation,
            );
        }
        let [main_us, candidate_us] = times.map(median);
        let [main_heap, candidate_heap] = bytes.map(median);
        assert!(main_us > 0 && candidate_us > 0);
        assert!(main_heap > 0 && candidate_heap > 0);
        println!(
            "PR11268_RESULT samples={} median_of={RUNS} main_us={main_us} candidate_us={candidate_us} main_bytes={main_heap} candidate_bytes={candidate_heap} time_ratio={:.3} heap_ratio={:.3}",
            SERIES * STEPS, candidate_us as f64 / main_us as f64,
            candidate_heap as f64 / main_heap as f64,
        );
    }
}
RUST
(
    cd "$work"
    export CARGO_TARGET_DIR="$target"
    export CARGO_PROFILE_RELEASE_DEBUG="${CARGO_PROFILE_RELEASE_DEBUG:-0}"
    rustc --version
    cargo test --locked -p promql --lib --profile "$profile" compare_vector_or_build_11268 \
        -- --ignored --nocapture --test-threads=1
) | tee "$tmpdir/output"
grep -q 'PR11268_RESULT samples=1200000 ' "$tmpdir/output"
