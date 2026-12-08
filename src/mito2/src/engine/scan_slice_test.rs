// Copyright 2023 Greptime Team
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

use std::collections::BTreeMap;
use std::num::NonZeroU64;
use std::sync::Arc;

use api::v1::{ColumnSchema, Row, Rows};
use common_recordbatch::adapter::{
    PIECE_WATERMARK_METRIC, PieceWatermark, PieceWatermarkAccumulator,
};
use datafusion::physical_plan::metrics::{ExecutionPlanMetricsSet, MetricValue};
use datafusion_expr::{col, lit};
use datatypes::arrow::array::UInt64Array;
use datatypes::value::Value;
use futures::TryStreamExt;
use partition::expr::{Operand, PartitionExpr, col as partition_col};
use store_api::region_engine::{QueryScanContext, RegionEngine};
use store_api::region_request::RegionRequest;
use store_api::storage::{CursorShard, RegionId, ScanRequest};

use crate::config::MitoConfig;
use crate::engine::MitoEngine;
use crate::error::Error;
use crate::read::stream::{ScanBatch, ScanBatchStream};
use crate::region::version::VersionBuilder;
use crate::sst::file::{FileMeta, RowSequenceProvenance};
use crate::sst::file_purger::NoopFilePurger;
use crate::test_util;
use crate::test_util::{CreateRequestBuilder, TestEnv};

/// The piece `tag_0 >= lo AND tag_0 < hi` of the test schema.
///
/// The bounds are the tag column's own strings: the reader compiles a piece expression into a
/// row filter of that column's type, so a numeric bound would not be evaluable at all.
pub(crate) fn piece(lo: &str, hi: &str) -> PartitionExpr {
    partition_col("tag_0")
        .gt_eq(Operand::Value(Value::String(lo.into())))
        .and(partition_col("tag_0").lt(Operand::Value(Value::String(hi.into()))))
}

/// The identity a piece cursor carries for [`piece`].
pub(crate) fn piece_identity(lo: &str, hi: &str) -> String {
    piece(lo, hi).as_json_str().unwrap()
}

/// A shard of the group it is filed under.
///
/// [`piece_scan`], [`piece_scan_creators`] and [`fenced_piece_scan`] state each shard's creator
/// as the key of the group they place it in, so a test states a piece's expression and cursor
/// and leaves the creator to the map. A test that builds a map itself states the creator itself
/// ([`CursorShard::new`]).
pub(crate) fn piece_shard(partition_expr: Option<String>, seq: u64) -> CursorShard {
    CursorShard::new(0, partition_expr, seq)
}

/// A whole-domain shard of the group it is filed under ([`piece_shard`]).
pub(crate) fn whole_domain_shard(seq: u64) -> CursorShard {
    piece_shard(None, seq)
}

/// Files `shards` under `creator`, which is the creator each of them states.
pub(crate) fn grouped(
    creators: impl IntoIterator<Item = (RegionId, Vec<CursorShard>)>,
) -> BTreeMap<u64, Vec<CursorShard>> {
    creators
        .into_iter()
        .map(|(region, shards)| {
            (
                region.as_u64(),
                shards
                    .into_iter()
                    .map(|shard| CursorShard {
                        creator: region.as_u64(),
                        ..shard
                    })
                    .collect::<Vec<_>>(),
            )
        })
        .collect()
}

/// The cursor of the piece `tag_0 in [lo, hi)` consumed up to `seq`.
pub(crate) fn piece_cursor(lo: &str, hi: &str, seq: u64) -> CursorShard {
    piece_shard(Some(piece_identity(lo, hi)), seq)
}

/// A physical-sequence read of `region` filtered by the pieces of `creator`'s domain, bounded by
/// the exact range `(min, max]`.
pub(crate) fn piece_scan(
    creator: RegionId,
    shards: Vec<CursorShard>,
    min: u64,
    max: u64,
) -> ScanRequest {
    ScanRequest {
        exact_sequence_range: true,
        read_row_sequence: true,
        memtable_min_sequence: Some(min),
        memtable_max_sequence: Some(max),
        creator_cursor_shards: Some(Arc::new(grouped([(creator, shards)]))),
        ..Default::default()
    }
}

/// A physical-sequence read of several creators at once, each bounded by its own pieces.
pub(crate) fn piece_scan_creators(
    creators: impl IntoIterator<Item = (RegionId, Vec<CursorShard>)>,
    min: u64,
    max: u64,
) -> ScanRequest {
    ScanRequest {
        exact_sequence_range: true,
        read_row_sequence: true,
        memtable_min_sequence: Some(min),
        memtable_max_sequence: Some(max),
        creator_cursor_shards: Some(Arc::new(grouped(creators))),
        ..Default::default()
    }
}

/// A piece-fenced read of `region`: every piece states its upper bound, and the read delivers
/// only rows of those pieces and states only the pieces it was asked for.
pub(crate) fn fenced_piece_scan(
    creators: impl IntoIterator<Item = (RegionId, Vec<CursorShard>)>,
    min: u64,
    max: u64,
) -> ScanRequest {
    ScanRequest {
        exact_sequence_range: true,
        read_row_sequence: true,
        piece_fenced: true,
        memtable_min_sequence: Some(min),
        memtable_max_sequence: Some(max),
        creator_cursor_shards: Some(Arc::new(grouped(creators))),
        ..Default::default()
    }
}

/// The same exact range without the physical-sequence opt-in: the legacy read every other caller
/// keeps using.
pub(crate) fn legacy_scan(min: u64, max: u64) -> ScanRequest {
    ScanRequest {
        exact_sequence_range: true,
        memtable_min_sequence: Some(min),
        memtable_max_sequence: Some(max),
        ..Default::default()
    }
}

/// Creates an append-only region that keeps the per-row sequences, with `sst_format` selecting
/// the SST format.
pub(crate) async fn create_region(
    engine: &MitoEngine,
    region: RegionId,
    sst_format: &str,
) -> Vec<ColumnSchema> {
    let request = CreateRequestBuilder::new()
        .insert_option("append_mode", "true")
        .insert_option("preserve_row_sequence", "true")
        .insert_option("sst_format", sst_format)
        .build();
    let schema = test_util::rows_schema(&request);
    engine
        .handle_request(region, RegionRequest::Create(request))
        .await
        .unwrap();
    schema
}

/// Creates the same region, held in `domain` as its partition expression.
pub(crate) async fn create_region_in_domain(
    engine: &MitoEngine,
    region: RegionId,
    domain: &PartitionExpr,
) -> Vec<ColumnSchema> {
    let request = CreateRequestBuilder::new()
        .insert_option("append_mode", "true")
        .insert_option("preserve_row_sequence", "true")
        .insert_option("sst_format", "primary_key")
        .partition_expr_json(Some(domain.as_json_str().unwrap()))
        .build();
    let schema = test_util::rows_schema(&request);
    engine
        .handle_request(region, RegionRequest::Create(request))
        .await
        .unwrap();
    schema
}

/// Writes five rows of the series `1` (the piece `[0, 5)`) and one row of the series `6` (the
/// piece `[5, 9)`), so the numbers 1..5 belong to the left piece and 6 to the right one.
pub(crate) async fn put_two_pieces(engine: &MitoEngine, region: RegionId, schema: &[ColumnSchema]) {
    let mut rows: Vec<Row> = test_util::build_rows_for_key("1", 0, 5, 0);
    rows.extend(test_util::build_rows_for_key("6", 5, 6, 0));
    test_util::put_rows(
        engine,
        region,
        Rows {
            schema: schema.to_vec(),
            rows,
        },
    )
    .await;
}

/// Scans one region through the scanner a datanode uses and returns `(timestamp, sequence)` of
/// every surviving row, sorted.
pub(crate) async fn scan_row_sequences(
    engine: &MitoEngine,
    region: RegionId,
    request: ScanRequest,
) -> Vec<(i64, u64)> {
    let stream = engine.scan_batch(region, request, true).await.unwrap();
    collect_row_sequences(stream).await
}

/// The `(timestamp, sequence)` of every surviving row of `stream`, sorted.
pub(crate) async fn collect_row_sequences(mut stream: ScanBatchStream) -> Vec<(i64, u64)> {
    let mut rows = Vec::new();
    while let Some(batch) = stream.try_next().await.unwrap() {
        let ScanBatch::RecordBatch(batch) = batch else {
            panic!("a flat scan yields record batches");
        };
        let num_columns = batch.num_columns();
        let time_index = batch.column(num_columns - 4).clone();
        let timestamps = crate::read::timestamp_array_to_i64_slice(&time_index);
        let sequences = batch
            .column(num_columns - 2)
            .as_any()
            .downcast_ref::<UInt64Array>()
            .expect("sequence column");
        for (idx, sequence) in sequences.values().iter().enumerate() {
            rows.push((timestamps[idx], *sequence));
        }
    }
    rows.sort_unstable();
    rows
}

/// Runs a scan that must not succeed and returns its error.
pub(crate) async fn scan_error(
    engine: &MitoEngine,
    region: RegionId,
    request: ScanRequest,
) -> Error {
    let mut stream = match engine.scan_batch(region, request, true).await {
        Ok(stream) => stream,
        Err(err) => return err,
    };
    loop {
        match stream.try_next().await {
            Ok(Some(_)) => continue,
            Ok(None) => panic!("an exact read that cannot prove its rows must fail"),
            Err(err) => return err,
        }
    }
}

/// The error opening `request` states, for a refusal that must not wait for a row to be read.
pub(crate) async fn scan_open_error(
    engine: &MitoEngine,
    region: RegionId,
    request: ScanRequest,
) -> Error {
    match engine.scan_batch(region, request, true).await {
        Ok(_) => panic!("a read that cannot serve its pieces must be refused before it opens"),
        Err(err) => err,
    }
}

/// Drains a scan the way a plan node runs one, and returns the piece watermarks it reported.
pub(crate) async fn scan_piece_watermarks(
    engine: &MitoEngine,
    region: RegionId,
    request: ScanRequest,
) -> Vec<PieceWatermark> {
    let scanner = engine.handle_query(region, request).await.unwrap();
    let metrics_set = ExecutionPlanMetricsSet::new();
    let mut stream = scanner
        .scan_partition(&QueryScanContext::default(), &metrics_set, 0)
        .unwrap();
    while stream.try_next().await.unwrap().is_some() {}
    piece_watermarks_of(&metrics_set)
}

/// The report the scan registered among `metrics_set`, read the way a consumer of the plan's
/// metrics reads it.
fn piece_watermarks_of(metrics_set: &ExecutionPlanMetricsSet) -> Vec<PieceWatermark> {
    metrics_set
        .clone_inner()
        .aggregate_by_name()
        .iter()
        .filter_map(|metric| match metric.value() {
            MetricValue::Custom { name, value } if name.as_ref() == PIECE_WATERMARK_METRIC => Some(
                value
                    .as_any()
                    .downcast_ref::<PieceWatermarkAccumulator>()
                    .map(PieceWatermarkAccumulator::report)
                    .unwrap_or_default(),
            ),
            _ => None,
        })
        .flatten()
        .collect()
}

/// A region's own file holding rows of two pieces is split by the expression each row satisfies:
/// the rows of the piece consumed up to 5 are not delivered again, and the row at 6 of the piece
/// consumed up to 2 still is. Bounding the whole file by one cursor cannot do that — the least
/// advanced one (2) re-delivers the rows 3, 4 and 5, the most advanced one (5) drops the row 6.
#[tokio::test]
async fn test_piece_scan_splits_own_file_rows_by_their_expression() {
    let mut env = TestEnv::with_prefix("test_piece_scan_splits_own_file_rows").await;
    let engine = env.create_engine(MitoConfig::default()).await;
    let region = RegionId::new(1, 1);

    let schema = create_region_in_domain(&engine, region, &piece("0", "9")).await;
    put_two_pieces(&engine, region, &schema).await;
    test_util::flush_region(&engine, region, None).await;

    let rows = scan_row_sequences(
        &engine,
        region,
        piece_scan(
            region,
            vec![piece_cursor("0", "5", 5), piece_cursor("5", "9", 2)],
            1,
            20,
        ),
    )
    .await;
    assert_eq!(
        vec![(5000, 6)],
        rows,
        "the row at 6 belongs to the piece consumed up to 2 and must be delivered; the rows at \
         3, 4 and 5 belong to the piece consumed up to 5 and must not be delivered again"
    );
}

/// A scan that does not opt in keeps the region-level floor: every row above the cursor is
/// delivered, including the rows a more advanced piece has already consumed.
#[tokio::test]
async fn test_legacy_scan_keeps_the_region_floor() {
    let mut env = TestEnv::with_prefix("test_legacy_scan_keeps_the_region_floor").await;
    let engine = env.create_engine(MitoConfig::default()).await;
    let region = RegionId::new(1, 1);

    let schema = create_region(&engine, region, "primary_key").await;
    put_two_pieces(&engine, region, &schema).await;
    test_util::flush_region(&engine, region, None).await;

    let rows = scan_row_sequences(&engine, region, legacy_scan(1, 20)).await;
    assert_eq!(
        vec![(1000, 2), (2000, 3), (3000, 4), (4000, 5), (5000, 6)],
        rows,
        "a read without the physical-sequence opt-in keeps bounding every row by one floor"
    );

    // The same floor bounds a time-series memtable.
    let memtable_region = RegionId::new(1, 2);
    let schema = create_region(&engine, memtable_region, "primary_key").await;
    put_two_pieces(&engine, memtable_region, &schema).await;
    let rows = scan_row_sequences(&engine, memtable_region, legacy_scan(1, 20)).await;
    assert_eq!(
        vec![(1000, 2), (2000, 3), (3000, 4), (4000, 5), (5000, 6)],
        rows,
        "the legacy memtable read keeps the region-level floor"
    );
}

/// The per-row decision survives a projection that does not carry the tag column: the scan adds
/// the columns the piece expressions reference as internal columns, so the output schema stays the
/// projected one and the piece is still resolved.
#[tokio::test]
async fn test_piece_scan_reads_the_piece_column_without_projecting_it() {
    let mut env = TestEnv::with_prefix("test_piece_scan_reads_piece_column").await;
    let engine = env.create_engine(MitoConfig::default()).await;
    let region = RegionId::new(1, 1);

    let schema = create_region_in_domain(&engine, region, &piece("0", "9")).await;
    put_two_pieces(&engine, region, &schema).await;
    test_util::flush_region(&engine, region, None).await;

    let mut request = piece_scan(
        region,
        vec![piece_cursor("0", "5", 5), piece_cursor("5", "9", 2)],
        1,
        20,
    );
    // Only the field column: `tag_0` is not projected.
    request.projection = Some(vec![1]);
    let rows = scan_row_sequences(&engine, region, request).await;
    assert_eq!(vec![(5000, 6)], rows);
}

/// Two pieces of one domain may both select the same series while owing different rows. The row
/// is then kept when **at least one** selecting piece still owes it under that piece's own
/// range — the intervals are never merged into one across the gap between them, and one piece's
/// bound never decides another's row.
///
/// The intervals `(0, 3]` and `(4, 8]` both select the series: the row at 6 belongs to the
/// second and must be delivered, and the row at 4 belongs to neither and must not.
#[tokio::test]
async fn test_piece_scan_keeps_a_row_owed_by_any_selecting_piece() {
    let mut env = TestEnv::with_prefix("test_piece_scan_any_selecting_piece").await;
    let engine = env.create_engine(MitoConfig::default()).await;

    let shards = || {
        vec![
            piece_cursor("0", "9", 0).with_until(3),
            piece_cursor("0", "9", 4).with_until(8),
        ]
    };
    let expected = vec![
        (0, 1),
        (1000, 2),
        (2000, 3),
        (4000, 5),
        (5000, 6),
        (6000, 7),
        (7000, 8),
    ];

    let region = RegionId::new(1, 1);
    let schema = create_region_in_domain(&engine, region, &piece("0", "9")).await;
    test_util::put_rows(
        &engine,
        region,
        Rows {
            schema,
            rows: test_util::build_rows_for_key("1", 0, 8, 0),
        },
    )
    .await;
    test_util::flush_region(&engine, region, None).await;

    let rows = scan_row_sequences(&engine, region, piece_scan(region, shards(), 0, 10)).await;
    assert_eq!(
        expected, rows,
        "a row is owed by any selecting piece, never by a range spanning the gap between two of \
         them"
    );
}

/// Two **distinct** expressions of one domain may overlap, so one physical row is attributed to
/// several pieces at once instead of to exactly one. The row is then delivered once when any
/// matching piece still owes it under that piece's own range, and omitted only when every
/// matching piece's range excludes it — no piece's cursor or upper bound decides another's row.
///
/// The rows of tag `7` match both `[0, 8)` and `[5, 9)`. With `[0, 8)` consumed up to 1 and its
/// delta ending at 3, `[5, 9)` consumed up to 0 and its delta ending at 4, the row numbered 1 is
/// owed by `[5, 9)` alone, the rows 2 and 3 by both and delivered once, the row 4 by `[5, 9)`
/// alone because the other delta ends at 3, and the rows above 4 by neither.
#[tokio::test]
async fn test_piece_scan_keeps_a_row_matching_two_overlapping_expressions() {
    let mut env = TestEnv::with_prefix("test_piece_scan_overlapping_expressions").await;
    let engine = env.create_engine(MitoConfig::default()).await;

    let shards = || {
        vec![
            piece_cursor("0", "8", 1).with_until(3),
            piece_cursor("5", "9", 0).with_until(4),
        ]
    };
    let all_rows = vec![
        (0, 1),
        (1000, 2),
        (2000, 3),
        (3000, 4),
        (4000, 5),
        (5000, 6),
        (6000, 7),
        (7000, 8),
    ];
    let expected = vec![(0, 1), (1000, 2), (2000, 3), (3000, 4)];

    let region = RegionId::new(1, 1);
    let schema = create_region_in_domain(&engine, region, &piece("0", "9")).await;
    test_util::put_rows(
        &engine,
        region,
        Rows {
            schema,
            rows: test_util::build_rows_for_key("7", 0, 8, 0),
        },
    )
    .await;
    test_util::flush_region(&engine, region, None).await;

    // Both pieces unbounded: every row exists, both expressions select it, and the rows are
    // numbered 1..8 in timestamp order.
    let rows = scan_row_sequences(
        &engine,
        region,
        piece_scan(
            region,
            vec![piece_cursor("0", "8", 0), piece_cursor("5", "9", 0)],
            0,
            20,
        ),
    )
    .await;
    assert_eq!(
        all_rows, rows,
        "every row of tag 7 is selected by both expressions and numbered 1..8"
    );

    let rows = scan_row_sequences(&engine, region, piece_scan(region, shards(), 0, 20)).await;
    assert_eq!(
        expected, rows,
        "a row two overlapping pieces select is delivered once while either still owes it, and \
         omitted once both ranges exclude it"
    );

    // Both pieces unbounded: every row exists, both expressions select it, and the rows are
    // numbered 1..8 in timestamp order.
    let rows = scan_row_sequences(
        &engine,
        region,
        piece_scan(
            region,
            vec![piece_cursor("0", "8", 0), piece_cursor("5", "9", 0)],
            0,
            20,
        ),
    )
    .await;
    assert_eq!(
        all_rows, rows,
        "every row of tag 7 is selected by both expressions and numbered 1..8"
    );

    let rows = scan_row_sequences(&engine, region, piece_scan(region, shards(), 0, 20)).await;
    assert_eq!(
        expected, rows,
        "a row two overlapping pieces select is delivered once while either still owes it, and \
         omitted once both ranges exclude it"
    );
}

/// A physical read of the region's own numbering reports the boundary the region has committed,
/// not the snapshot it was given: the rows a round returns say nothing about the range it read,
/// and a round that read `(3, 20]` of a region that committed 7 completed 7.
#[tokio::test]
async fn test_piece_scan_reports_the_boundary_the_region_committed() {
    let mut env = TestEnv::with_prefix("test_piece_scan_reports_committed").await;
    let engine = env.create_engine(MitoConfig::default()).await;
    let region = RegionId::new(1, 1);

    let schema = create_region(&engine, region, "primary_key").await;
    test_util::put_rows(
        &engine,
        region,
        Rows {
            schema,
            // Rows numbered 1..=7, timestamped 0..=6000.
            rows: test_util::build_rows_for_key("1", 0, 7, 0),
        },
    )
    .await;
    test_util::flush_region(&engine, region, None).await;

    // Consumed up to 3, read up to 20, and the region committed 7: the round completed (3, 7].
    let report = scan_piece_watermarks(
        &engine,
        region,
        piece_scan(region, vec![whole_domain_shard(3)], 0, 20),
    )
    .await;

    assert_eq!(
        vec![PieceWatermark {
            scanned_region: region.as_u64(),
            creator: region.as_u64(),
            partition_expr: None,
            seq_h: 7,
        }],
        report,
        "a physical read of its own numbering reports what the region committed in its own clock, \
         not the snapshot the read was given"
    );
}

/// A piece of this region's own numbering that states an upper bound is read and stated at exactly
/// that bound: the round signs the fence it was given, never a narrower figure taken from what the
/// region had committed when it was read.
#[tokio::test]
async fn test_piece_scan_states_an_own_bound_as_it_was_given() {
    let mut env = TestEnv::with_prefix("test_piece_scan_states_given_bound").await;
    let engine = env.create_engine(MitoConfig::default()).await;
    let region = RegionId::new(1, 1);

    let schema = create_region(&engine, region, "primary_key").await;
    test_util::put_rows(
        &engine,
        region,
        Rows {
            schema,
            // Rows numbered 1..=3, timestamped 0..=2000.
            rows: test_util::build_rows_for_key("1", 0, 3, 0),
        },
    )
    .await;
    test_util::flush_region(&engine, region, None).await;
    assert_eq!(
        3,
        committed_sequence(&engine, region),
        "the region has committed three numbers"
    );

    // The piece is given the bound 10, far above anything the region has written.
    let request = piece_scan(region, vec![whole_domain_shard(0).with_until(10)], 0, 20);
    assert_eq!(
        vec![(0, 1), (1000, 2), (2000, 3)],
        scan_row_sequences(&engine, region, request.clone()).await,
        "the round reads every row the region holds"
    );

    assert_eq!(
        vec![PieceWatermark {
            scanned_region: region.as_u64(),
            creator: region.as_u64(),
            partition_expr: None,
            seq_h: 10,
        }],
        scan_piece_watermarks(&engine, region, request).await,
        "an own piece states back the bound it was given, not the 3 the region had committed: \
         capping it would shorten the range the caller fenced"
    );
}

/// A memtable holds rows the region itself allocated, so a round that read 1..=5 from a flushed
/// file and 6..=10 from the memtable reports the same boundary as one that read only files: both
/// are the region's own numbering, and the figure is what it committed, not what either source
/// returned.
#[tokio::test]
async fn test_piece_scan_reports_the_memtable_piece_at_the_committed_boundary() {
    let mut env = TestEnv::with_prefix("test_piece_scan_reports_memtable").await;
    let engine = env.create_engine(MitoConfig::default()).await;
    let region = RegionId::new(1, 1);

    let schema = create_region(&engine, region, "primary_key").await;
    test_util::put_rows(
        &engine,
        region,
        Rows {
            schema: schema.clone(),
            // Rows numbered 1..=5, timestamped 0..=4000.
            rows: test_util::build_rows_for_key("1", 0, 5, 0),
        },
    )
    .await;
    test_util::flush_region(&engine, region, None).await;
    test_util::put_rows(
        &engine,
        region,
        Rows {
            schema,
            // Rows numbered 6..=10, timestamped 5000..=9000.
            rows: test_util::build_rows_for_key("1", 5, 10, 0),
        },
    )
    .await;

    // Consumed up to 0, read up to 20: the file delivers 1..=5 and the memtable 6..=10.
    let first = piece_scan(region, vec![whole_domain_shard(0)], 0, 20);
    let rows = scan_row_sequences(&engine, region, first.clone()).await;
    assert_eq!(
        vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        rows.iter()
            .map(|(_, sequence)| *sequence)
            .collect::<Vec<_>>(),
        "the file delivers 1..=5 and the memtable 6..=10"
    );

    let report = scan_piece_watermarks(&engine, region, first.clone()).await;
    assert_eq!(
        vec![PieceWatermark {
            scanned_region: region.as_u64(),
            creator: region.as_u64(),
            partition_expr: None,
            seq_h: 10,
        }],
        report,
        "the memtable rows are the holder's own numbering, so the report states the 10 the region \
         committed rather than the 5 only the file holds"
    );

    // The next round reads above what the first one reported, so the rows it already delivered
    // are not delivered a second time.
    let second = piece_scan(region, vec![whole_domain_shard(10)], 10, 20);
    let rows = scan_row_sequences(&engine, region, second.clone()).await;
    assert!(
        rows.is_empty(),
        "a round above the reported bound delivers nothing again, got {rows:?}"
    );

    assert_eq!(
        vec![PieceWatermark {
            scanned_region: region.as_u64(),
            creator: region.as_u64(),
            partition_expr: None,
            seq_h: 10,
        }],
        scan_piece_watermarks(&engine, region, second).await,
        "a round that started above everything the region committed still states 10: the region \
         has written nothing above it, so a cursor at the snapshot it was given would skip the \
         rows committed into that range later"
    );
}

/// A file a repartition moved keeps the numbers its creator allocated, so the region holding it
/// reports them in the creator's clock while its own file stays in its own: a consumer tells the
/// two apart by `creator`, which is how it notices the split.
#[tokio::test]
async fn test_piece_scan_reports_an_adopted_file_in_its_creators_clock() {
    let mut env = TestEnv::with_prefix("test_piece_scan_adopted_file_clock").await;
    let engine = env.create_engine(MitoConfig::default()).await;
    let region = RegionId::new(1, 1);
    let creator = RegionId::new(1, 0);

    let schema = create_region(&engine, region, "primary_key").await;
    // Two rows this region allocated, numbered 1 and 2.
    test_util::put_rows(
        &engine,
        region,
        Rows {
            schema: schema.clone(),
            rows: test_util::build_rows_for_key("1", 0, 2, 0),
        },
    )
    .await;
    test_util::flush_region(&engine, region, None).await;

    // Nine rows the creator allocated, numbered 1..=9 and left where it wrote them.
    create_region(&engine, creator, "primary_key").await;
    test_util::put_rows(
        &engine,
        creator,
        Rows {
            schema,
            rows: test_util::build_rows_for_key("1", 0, 9, 0),
        },
    )
    .await;
    test_util::flush_region(&engine, creator, None).await;
    adopt_file(&engine, region, only_file(&engine, creator));

    // The creator consumed up to 5, so 6..=9 is what its file delivered. This region states no
    // cursor of its own, so its own file is bounded by the read's `(0, 20]` alone.
    let report = scan_piece_watermarks(
        &engine,
        region,
        piece_scan(creator, vec![whole_domain_shard(5)], 0, 20),
    )
    .await;

    assert_eq!(
        vec![
            PieceWatermark {
                scanned_region: region.as_u64(),
                creator: creator.as_u64(),
                partition_expr: None,
                seq_h: 9,
            },
            PieceWatermark {
                scanned_region: region.as_u64(),
                creator: region.as_u64(),
                partition_expr: None,
                seq_h: 2,
            },
        ],
        report,
        "an adopted file reports the greatest sequence its creator allocated, and the holder's own \
         file its own"
    );
}

/// A report mirrors the request, not the file it read: the creator was asked for its whole domain,
/// so the boundary its file states is reported under that piece — neither the domain its file was
/// written in nor the holder's. The holder's own rows state the holder's own domain, which no piece
/// of this request names.
#[tokio::test]
async fn test_piece_scan_reports_a_foreign_file_under_the_requested_piece() {
    let mut env = TestEnv::with_prefix("test_piece_scan_holder_domain").await;
    let engine = env.create_engine(MitoConfig::default()).await;
    let region = RegionId::new(1, 1);
    let creator = RegionId::new(1, 0);
    let holder_domain = piece("0", "9");

    // Two rows this region allocated, held under `[0, 9)`.
    let schema = create_region_in_domain(&engine, region, &holder_domain).await;
    test_util::put_rows(
        &engine,
        region,
        Rows {
            schema: schema.clone(),
            rows: test_util::build_rows_for_key("1", 0, 2, 0),
        },
    )
    .await;
    test_util::flush_region(&engine, region, None).await;

    // Nine rows the creator allocated and wrote under `[0, 5)`, left where it wrote them.
    create_region_in_domain(&engine, creator, &piece("0", "5")).await;
    test_util::put_rows(
        &engine,
        creator,
        Rows {
            schema,
            rows: test_util::build_rows_for_key("1", 0, 9, 0),
        },
    )
    .await;
    test_util::flush_region(&engine, creator, None).await;
    adopt_file(&engine, region, only_file(&engine, creator));

    // The creator consumed up to 5, so 6..=9 is what its file delivered.
    let report = scan_piece_watermarks(
        &engine,
        region,
        piece_scan(creator, vec![whole_domain_shard(5)], 0, 20),
    )
    .await;

    assert_eq!(
        vec![
            PieceWatermark {
                scanned_region: region.as_u64(),
                creator: creator.as_u64(),
                partition_expr: None,
                seq_h: 9,
            },
            PieceWatermark {
                scanned_region: region.as_u64(),
                creator: region.as_u64(),
                partition_expr: Some(holder_domain.as_json_str().unwrap()),
                seq_h: 2,
            },
        ],
        report,
        "a foreign file reports its creator's numbers under the piece the request named, not under \
         the domain its creator wrote it in, and not under the holder's"
    );
}

/// One creator region can be asked for several pieces of its domain at once. Each is read and
/// reported separately, and a piece without a bound of its own states the boundary the files of
/// its creator state — one entry per requested piece, never one entry for the file as a whole.
#[tokio::test]
async fn test_piece_scan_reports_each_requested_piece_of_one_creator() {
    let mut env = TestEnv::with_prefix("test_piece_scan_requested_pieces").await;
    let engine = env.create_engine(MitoConfig::default()).await;
    let region = RegionId::new(1, 1);
    let creator = RegionId::new(1, 0);
    let holder_domain = piece("0", "9");

    // Five rows of the piece `[0, 5)` numbered 1..=5 and the row of the piece `[5, 9)` numbered 6,
    // left where their creator wrote them.
    let schema = create_region_in_domain(&engine, creator, &holder_domain).await;
    put_two_pieces(&engine, creator, &schema).await;
    test_util::flush_region(&engine, creator, None).await;

    create_region_in_domain(&engine, region, &holder_domain).await;
    adopt_file(&engine, region, only_file(&engine, creator));

    let left = piece_identity("0", "5");
    let right = piece_identity("5", "9");
    let round = piece_scan(
        creator,
        vec![
            piece_shard(Some(left.clone()), 3),
            piece_shard(Some(right.clone()), 0),
        ],
        0,
        20,
    );
    let rows = scan_row_sequences(&engine, region, round.clone()).await;
    assert_eq!(
        vec![(3000, 4), (4000, 5), (5000, 6)],
        rows,
        "each requested piece delivers the rows above its own cursor: 4 and 5 of `[0, 5)`, and 6 \
         of `[5, 9)`"
    );

    let report = scan_piece_watermarks(&engine, region, round).await;
    assert_eq!(
        vec![
            PieceWatermark {
                scanned_region: region.as_u64(),
                creator: creator.as_u64(),
                partition_expr: Some(left),
                seq_h: 6,
            },
            PieceWatermark {
                scanned_region: region.as_u64(),
                creator: creator.as_u64(),
                partition_expr: Some(right),
                seq_h: 6,
            },
            PieceWatermark {
                scanned_region: region.as_u64(),
                creator: region.as_u64(),
                partition_expr: Some(holder_domain.as_json_str().unwrap()),
                seq_h: 0,
            },
        ],
        report,
        "each requested piece reports the boundary its creator's file states, which both are read \
         to, and the holder that has committed nothing of its own states 0 under its own domain"
    );
}

/// A read that keeps no per-row sequence says nothing about a piece: it read everything the region
/// had up to the sequence it opened at, capped by what the region has committed, which is one bound
/// for its whole domain.
#[tokio::test]
async fn test_legacy_scan_reports_one_whole_domain_bound() {
    let mut env = TestEnv::with_prefix("test_legacy_scan_reports_whole_domain").await;
    let engine = env.create_engine(MitoConfig::default()).await;
    let region = RegionId::new(1, 1);

    let schema = create_region(&engine, region, "primary_key").await;
    put_two_pieces(&engine, region, &schema).await;
    test_util::flush_region(&engine, region, None).await;

    let report = scan_piece_watermarks(&engine, region, legacy_scan(1, 20)).await;
    assert_eq!(
        vec![PieceWatermark {
            scanned_region: region.as_u64(),
            creator: region.as_u64(),
            partition_expr: None,
            seq_h: 6,
        }],
        report,
        "a read without the physical-sequence opt-in reports what its holder committed, not the \
         snapshot it was given"
    );

    // The same holds when the scan delivers nothing at all.
    let empty = RegionId::new(1, 2);
    create_region(&engine, empty, "primary_key").await;
    let report = scan_piece_watermarks(&engine, empty, legacy_scan(0, 11)).await;
    assert_eq!(
        vec![PieceWatermark {
            scanned_region: empty.as_u64(),
            creator: empty.as_u64(),
            partition_expr: None,
            seq_h: 0,
        }],
        report,
        "a holder that committed nothing states 0, above which no row of it exists yet"
    );
}

/// One split round on the real engine, end to end: the holder reads the file its creator left it
/// exactly where that creator's cursor stopped, reports the boundary it read each piece to, and the
/// next round continues from those reported numbers. The consumed rows are not replayed, the live ones are not
/// lost, and the holder's own rows keep advancing in the holder's own clock.
#[tokio::test]
async fn test_split_round_advances_by_the_reported_watermarks() {
    let mut env = TestEnv::with_prefix("test_split_round_advances").await;
    let engine = env.create_engine(MitoConfig::default()).await;
    // The region `1::0` split into `1::1`, which now holds the file where its creator wrote it.
    let creator = RegionId::new(1, 0);
    let holder = RegionId::new(1, 1);
    let holder_domain = piece("0", "9");
    let holder_expr = piece_identity("0", "9");

    // Nine rows numbered 1..=9 by their creator, written under the creator's domain `[0, 5)`.
    let schema = create_region_in_domain(&engine, creator, &piece("0", "5")).await;
    test_util::put_rows(
        &engine,
        creator,
        Rows {
            schema,
            rows: test_util::build_rows_for_key("1", 0, 9, 0),
        },
    )
    .await;
    test_util::flush_region(&engine, creator, None).await;
    let file = only_file(&engine, creator);
    assert_eq!(
        creator, file.region_id,
        "the file belongs to the region that allocated its rows' numbers"
    );
    assert_eq!(
        Some(RowSequenceProvenance::Original),
        file.physical_row_sequence_proof(),
        "the creator's flush states the numbers its bytes carry"
    );

    let holder_schema = create_region_in_domain(&engine, holder, &holder_domain).await;
    adopt_file(&engine, holder, file);

    // The creator consumed up to 5 before the split, so its file owes 6..=9. The holder allocated
    // no number of its own yet, so its own domain is `(0, 0]` — below every number of the file.
    let own_cursor = committed_sequence(&engine, holder);
    assert_eq!(
        0, own_cursor,
        "the holder's own clock starts at zero and adopting a file allocates no number"
    );
    let piece_of = |region: RegionId, seq: u64| {
        CursorShard::new(region.as_u64(), Some(holder_expr.clone()), seq)
    };
    let creator_piece = |seq: u64| piece_of(creator, seq);

    // Round 1: the consumed rows 1..=5 are not replayed, the live rows 6..=9 are delivered although
    // the holder's own bound sits below them, and the report states where each piece stopped.
    let round1 = piece_scan(creator, vec![creator_piece(5)], own_cursor, own_cursor);
    let rows = scan_row_sequences(&engine, holder, round1.clone()).await;
    assert_eq!(
        vec![(5000, 6), (6000, 7), (7000, 8), (8000, 9)],
        rows,
        "the round delivers exactly the rows above the creator's cursor: 1..=5 are consumed and \
         not replayed, 6..=9 are live and not lost"
    );
    let report = scan_piece_watermarks(&engine, holder, round1).await;
    assert_eq!(
        vec![
            PieceWatermark {
                scanned_region: holder.as_u64(),
                creator: creator.as_u64(),
                partition_expr: Some(holder_expr.clone()),
                seq_h: 9,
            },
            PieceWatermark {
                scanned_region: holder.as_u64(),
                creator: holder.as_u64(),
                partition_expr: Some(holder_expr.clone()),
                seq_h: 0,
            },
        ],
        report,
        "the report states the boundary the creator's file ends at, in the creator's clock and \
         under the piece the round requested, and what the holder itself committed"
    );

    // Round 2 starts from what round 1 reported, so the creator's file owes nothing.
    let reported_creator = watermark_of(&report, creator);
    let reported_own = watermark_of(&report, holder);
    assert_eq!(
        9, reported_creator,
        "round 1 read the creator's file to the boundary it states, which is where round 2 \
         starts"
    );
    let round2 = piece_scan(
        creator,
        vec![creator_piece(reported_creator)],
        reported_own,
        reported_own,
    );
    let rows = scan_row_sequences(&engine, holder, round2.clone()).await;
    assert!(
        rows.is_empty(),
        "a round that starts where the reported watermark stopped has nothing to replay, got \
         {rows:?}"
    );
    let report = scan_piece_watermarks(&engine, holder, round2).await;
    assert_eq!(
        vec![
            PieceWatermark {
                scanned_region: holder.as_u64(),
                creator: creator.as_u64(),
                partition_expr: Some(holder_expr.clone()),
                seq_h: reported_creator,
            },
            PieceWatermark {
                scanned_region: holder.as_u64(),
                creator: holder.as_u64(),
                partition_expr: Some(holder_expr.clone()),
                seq_h: reported_own,
            },
        ],
        report,
        "a round that read nothing new states the creator's file at the boundary it still ends \
         at, and the holder's own domain at what it committed"
    );

    // The holder keeps writing in its own clock: two rows numbered 1 and 2 by the holder itself.
    test_util::put_rows(
        &engine,
        holder,
        Rows {
            schema: holder_schema,
            rows: test_util::build_rows_for_key("1", 9, 11, 0),
        },
    )
    .await;
    test_util::flush_region(&engine, holder, None).await;
    let own_upper = committed_sequence(&engine, holder);
    assert_eq!(
        2, own_upper,
        "the two rows the holder wrote are numbered 1 and 2 in its own clock"
    );

    // The next round states both cursors: the creator's reported watermark and the holder's own.
    let mut round3 = piece_scan(
        creator,
        vec![creator_piece(reported_creator)],
        reported_own,
        own_upper,
    );
    round3.creator_cursor_shards = Some(Arc::new(BTreeMap::from([
        (creator.as_u64(), vec![piece_of(creator, reported_creator)]),
        (holder.as_u64(), vec![piece_of(holder, reported_own)]),
    ])));
    let rows = scan_row_sequences(&engine, holder, round3.clone()).await;
    assert_eq!(
        vec![(9000, 1), (10000, 2)],
        rows,
        "the next round delivers only the rows the holder wrote after the split, in its own \
         numbering, and replays nothing of the creator's file"
    );
    let report = scan_piece_watermarks(&engine, holder, round3).await;
    assert_eq!(
        vec![
            PieceWatermark {
                scanned_region: holder.as_u64(),
                creator: creator.as_u64(),
                partition_expr: Some(holder_expr.clone()),
                seq_h: 9,
            },
            PieceWatermark {
                scanned_region: holder.as_u64(),
                creator: holder.as_u64(),
                partition_expr: Some(holder_expr),
                seq_h: 2,
            },
        ],
        report,
        "the holder's own piece advances to what the holder committed, and the creator's file is \
         still read to the boundary it states"
    );
}

/// A region that never left its own domain keeps one cursor per piece: the rows of `[0, 5)` above
/// 3 and the rows of `[5, 9)` above 6 are delivered separately, each piece reports the boundary the
/// region committed under its own expression, and the round that starts from those two reported
/// numbers delivers nothing again. One piece's progress never clips another piece's rows.
#[tokio::test]
async fn test_piece_scan_keeps_each_own_piece_cursor_across_rounds() {
    let mut env = TestEnv::with_prefix("test_piece_scan_own_piece_cursors").await;
    let engine = env.create_engine(MitoConfig::default()).await;
    let region = RegionId::new(1, 1);
    let left = piece_identity("0", "5");
    let right = piece_identity("5", "9");

    let schema = create_region_in_domain(&engine, region, &piece("0", "9")).await;
    test_util::put_rows(
        &engine,
        region,
        Rows {
            schema: schema.clone(),
            // Rows numbered 1..=5, all inside `[0, 5)`.
            rows: test_util::build_rows_for_key("1", 0, 5, 0),
        },
    )
    .await;
    test_util::put_rows(
        &engine,
        region,
        Rows {
            schema,
            // Rows numbered 6..=10, all inside `[5, 9)`.
            rows: test_util::build_rows_for_key("6", 5, 10, 0),
        },
    )
    .await;
    test_util::flush_region(&engine, region, None).await;

    let round = |left_seq: u64, right_seq: u64| {
        piece_scan(
            region,
            vec![
                piece_shard(Some(left.clone()), left_seq),
                piece_shard(Some(right.clone()), right_seq),
            ],
            0,
            10,
        )
    };

    let first = round(3, 6);
    let rows = scan_row_sequences(&engine, region, first.clone()).await;
    assert_eq!(
        vec![
            (3000, 4),
            (4000, 5),
            (6000, 7),
            (7000, 8),
            (8000, 9),
            (9000, 10)
        ],
        rows,
        "each piece delivers the rows above its own cursor: 4 and 5 of `[0, 5)`, and 7..=10 of \
         `[5, 9)`"
    );

    let report = scan_piece_watermarks(&engine, region, first).await;
    assert_eq!(
        vec![
            PieceWatermark {
                scanned_region: region.as_u64(),
                creator: region.as_u64(),
                partition_expr: Some(left.clone()),
                seq_h: 10,
            },
            PieceWatermark {
                scanned_region: region.as_u64(),
                creator: region.as_u64(),
                partition_expr: Some(right.clone()),
                seq_h: 10,
            },
        ],
        report,
        "each piece reports the boundary the region committed, whatever rows of it the round \
         returned"
    );

    let second = round(
        watermark_of_piece(&report, region, &left),
        watermark_of_piece(&report, region, &right),
    );
    let rows = scan_row_sequences(&engine, region, second.clone()).await;
    assert!(
        rows.is_empty(),
        "a round started from both reported pieces has nothing to replay, got {rows:?}"
    );

    assert_eq!(
        vec![
            PieceWatermark {
                scanned_region: region.as_u64(),
                creator: region.as_u64(),
                partition_expr: Some(left),
                seq_h: 10,
            },
            PieceWatermark {
                scanned_region: region.as_u64(),
                creator: region.as_u64(),
                partition_expr: Some(right),
                seq_h: 10,
            },
        ],
        scan_piece_watermarks(&engine, region, second).await,
        "the round names the pieces it dispatched again, each at the boundary it was read to"
    );
}

/// A memtable holds the rows of every piece of this region's own numbering at once, and one
/// region-level floor cannot bound them separately: each requested piece keeps the rows above its
/// own cursor and drops the ones it has already consumed, so the least advanced piece's floor never
/// delivers the rows a more advanced piece consumed.
#[tokio::test]
async fn test_piece_scan_keeps_each_own_piece_cursor_of_a_memtable() {
    let mut env = TestEnv::with_prefix("test_piece_scan_own_memtable_pieces").await;
    let engine = env.create_engine(MitoConfig::default()).await;
    let region = RegionId::new(1, 1);
    let left = piece_identity("0", "5");
    let right = piece_identity("5", "9");

    let schema = create_region_in_domain(&engine, region, &piece("0", "9")).await;
    // Rows numbered 1..=5, all inside `[0, 5)`, and 6..=10, all inside `[5, 9)`, none flushed.
    test_util::put_rows(
        &engine,
        region,
        Rows {
            schema: schema.clone(),
            rows: test_util::build_rows_for_key("1", 0, 5, 0),
        },
    )
    .await;
    test_util::put_rows(
        &engine,
        region,
        Rows {
            schema,
            rows: test_util::build_rows_for_key("6", 5, 10, 0),
        },
    )
    .await;

    let round = |left_seq: u64, right_seq: u64| {
        piece_scan(
            region,
            vec![
                piece_shard(Some(left.clone()), left_seq),
                piece_shard(Some(right.clone()), right_seq),
            ],
            0,
            20,
        )
    };

    assert_eq!(
        vec![
            (3000, 4),
            (4000, 5),
            (6000, 7),
            (7000, 8),
            (8000, 9),
            (9000, 10)
        ],
        scan_row_sequences(&engine, region, round(3, 6)).await,
        "the left piece delivers 4 and 5, the right one 7..=10, and the least advanced piece's \
         floor delivers neither the row at 6 the right piece consumed nor any row twice"
    );

    assert_eq!(
        vec![(5000, 6), (6000, 7), (7000, 8), (8000, 9), (9000, 10)],
        scan_row_sequences(&engine, region, round(5, 2)).await,
        "with the other pieces' cursors exchanged the same memtable delivers only the rows the \
         right piece still owes, not the rows of the piece that consumed them"
    );
}

/// A holder reads two files of two creators, each file written under its creator's own expression:
/// a request that names the holder's piece for both bounds each creator's rows by that creator's
/// cursor and reports them in that creator's clock. No creator's progress decides another's rows,
/// and the round started from the report replays nothing.
#[tokio::test]
async fn test_piece_scan_keeps_each_creator_cursor_of_two_adopted_files() {
    let mut env = TestEnv::with_prefix("test_piece_scan_two_creators").await;
    let engine = env.create_engine(MitoConfig::default()).await;
    let holder = RegionId::new(1, 1);
    let first_creator = RegionId::new(1, 0);
    let second_creator = RegionId::new(1, 2);
    let holder_domain = piece("0", "9");
    let expr = piece_identity("0", "9");

    // Nine rows numbered 1..=9 by their creator under its own `[0, 5)`.
    let schema = create_region_in_domain(&engine, first_creator, &piece("0", "5")).await;
    test_util::put_rows(
        &engine,
        first_creator,
        Rows {
            schema,
            rows: test_util::build_rows_for_key("1", 0, 9, 0),
        },
    )
    .await;
    test_util::flush_region(&engine, first_creator, None).await;
    let first_file = only_file(&engine, first_creator);

    // Four rows numbered 1..=4 by their creator under its own `[0, 9)`.
    let schema = create_region_in_domain(&engine, second_creator, &holder_domain).await;
    test_util::put_rows(
        &engine,
        second_creator,
        Rows {
            schema,
            rows: test_util::build_rows_for_key("1", 0, 4, 0),
        },
    )
    .await;
    test_util::flush_region(&engine, second_creator, None).await;
    let second_file = only_file(&engine, second_creator);

    create_region_in_domain(&engine, holder, &holder_domain).await;
    adopt_file(&engine, holder, first_file);
    adopt_file(&engine, holder, second_file);

    let round = |first_seq: u64, second_seq: u64| {
        piece_scan_creators(
            [
                (
                    first_creator,
                    vec![piece_shard(Some(expr.clone()), first_seq)],
                ),
                (
                    second_creator,
                    vec![piece_shard(Some(expr.clone()), second_seq)],
                ),
            ],
            0,
            0,
        )
    };

    let first = round(5, 2);
    let rows = scan_row_sequences(&engine, holder, first.clone()).await;
    assert_eq!(
        vec![
            (2000, 3),
            (3000, 4),
            (5000, 6),
            (6000, 7),
            (7000, 8),
            (8000, 9)
        ],
        rows,
        "each creator's file delivers the rows above that creator's own cursor: 6..=9 of the \
         first and 3, 4 of the second"
    );

    let report = scan_piece_watermarks(&engine, holder, first).await;
    assert_eq!(
        vec![
            PieceWatermark {
                scanned_region: holder.as_u64(),
                creator: first_creator.as_u64(),
                partition_expr: Some(expr.clone()),
                seq_h: 9,
            },
            PieceWatermark {
                scanned_region: holder.as_u64(),
                creator: holder.as_u64(),
                partition_expr: Some(expr.clone()),
                seq_h: 0,
            },
            PieceWatermark {
                scanned_region: holder.as_u64(),
                creator: second_creator.as_u64(),
                partition_expr: Some(expr.clone()),
                seq_h: 4,
            },
        ],
        report,
        "each creator reports the boundary its own file states under the piece the request named, \
         and the holder that has committed nothing states 0"
    );

    let second = round(
        watermark_of(&report, first_creator),
        watermark_of(&report, second_creator),
    );
    let rows = scan_row_sequences(&engine, holder, second.clone()).await;
    assert!(
        rows.is_empty(),
        "a round started from both reported creators has nothing to replay, got {rows:?}"
    );
    assert_eq!(
        vec![
            PieceWatermark {
                scanned_region: holder.as_u64(),
                creator: first_creator.as_u64(),
                partition_expr: Some(expr.clone()),
                seq_h: 9,
            },
            PieceWatermark {
                scanned_region: holder.as_u64(),
                creator: holder.as_u64(),
                partition_expr: Some(expr.clone()),
                seq_h: 0,
            },
            PieceWatermark {
                scanned_region: holder.as_u64(),
                creator: second_creator.as_u64(),
                partition_expr: Some(expr),
                seq_h: 4,
            },
        ],
        scan_piece_watermarks(&engine, holder, second).await,
        "the round that read nothing new states the same boundaries, in creator order"
    );
}

/// A merged holder keeps a file it wrote and one it adopted under the same expression: both fall
/// in the left half of its domain, and the request names that half for both creators. Each
/// creator's rows are bounded by that creator's cursor and reported in that creator's own clock,
/// so one expression under two creators never mixes their progress; the round started from the
/// report replays nothing.
#[tokio::test]
async fn test_piece_scan_keeps_two_creators_of_one_piece_apart() {
    let mut env = TestEnv::with_prefix("test_piece_scan_merged_creators").await;
    let engine = env.create_engine(MitoConfig::default()).await;
    let holder = RegionId::new(1, 1);
    let creator = RegionId::new(1, 0);
    let holder_domain = piece("0", "9");
    let left_domain = piece("0", "5");
    let left = piece_identity("0", "5");

    // Five rows the holder wrote itself, numbered 1..=5 in its own left half.
    let schema = create_region_in_domain(&engine, holder, &holder_domain).await;
    test_util::put_rows(
        &engine,
        holder,
        Rows {
            schema,
            rows: test_util::build_rows_for_key("1", 0, 5, 0),
        },
    )
    .await;
    test_util::flush_region(&engine, holder, None).await;

    // Nine rows the creator wrote under `[0, 5)`, left where it wrote them and adopted by the
    // holder.
    let schema = create_region_in_domain(&engine, creator, &left_domain).await;
    test_util::put_rows(
        &engine,
        creator,
        Rows {
            schema,
            rows: test_util::build_rows_for_key("1", 0, 9, 0),
        },
    )
    .await;
    test_util::flush_region(&engine, creator, None).await;
    adopt_file(&engine, holder, only_file(&engine, creator));

    let round = |holder_seq: u64, creator_seq: u64| {
        piece_scan_creators(
            [
                (holder, vec![piece_shard(Some(left.clone()), holder_seq)]),
                (creator, vec![piece_shard(Some(left.clone()), creator_seq)]),
            ],
            0,
            5,
        )
    };

    let first = round(3, 5);
    let rows = scan_row_sequences(&engine, holder, first.clone()).await;
    assert_eq!(
        vec![
            (3000, 4),
            (4000, 5),
            (5000, 6),
            (6000, 7),
            (7000, 8),
            (8000, 9)
        ],
        rows,
        "the holder's own file delivers 4 and 5 and the adopted one 6..=9, each above its own \
         creator's cursor"
    );

    let report = scan_piece_watermarks(&engine, holder, first).await;
    assert_eq!(
        vec![
            PieceWatermark {
                scanned_region: holder.as_u64(),
                creator: creator.as_u64(),
                partition_expr: Some(left.clone()),
                seq_h: 9,
            },
            PieceWatermark {
                scanned_region: holder.as_u64(),
                creator: holder.as_u64(),
                partition_expr: Some(left.clone()),
                seq_h: 5,
            },
        ],
        report,
        "the same expression reports two creators apart, each in its own clock"
    );

    let second = round(
        watermark_of(&report, holder),
        watermark_of(&report, creator),
    );
    let rows = scan_row_sequences(&engine, holder, second.clone()).await;
    assert!(
        rows.is_empty(),
        "a round started from both reported creators has nothing to replay, got {rows:?}"
    );
    assert_eq!(
        vec![
            PieceWatermark {
                scanned_region: holder.as_u64(),
                creator: creator.as_u64(),
                partition_expr: Some(left.clone()),
                seq_h: 9,
            },
            PieceWatermark {
                scanned_region: holder.as_u64(),
                creator: holder.as_u64(),
                partition_expr: Some(left),
                seq_h: 5,
            },
        ],
        scan_piece_watermarks(&engine, holder, second).await,
        "the round that read nothing new states each creator's boundary under the piece it named"
    );
}

/// The same region read before and after a repartition: before, one domain holds the rows of both
/// halves and one piece bounds them; after, the region keeps its half and the half it gave up is
/// adopted by the region that now owns it. The two after rounds deliver exactly the rows the
/// before round delivered — none lost, none duplicated — and the given-up half states its SeqH in
/// the clock of the region that allocated it, under the piece its new holder asked for.
#[tokio::test]
async fn test_piece_scan_reports_the_same_rows_before_and_after_a_repartition() {
    let mut env = TestEnv::with_prefix("test_piece_scan_repartition").await;
    let engine = env.create_engine(MitoConfig::default()).await;
    let source = RegionId::new(1, 0);
    let other = RegionId::new(1, 1);
    let whole_domain = piece("0", "9");
    let whole = piece_identity("0", "9");
    let left = piece_identity("0", "5");
    let right = piece_identity("5", "9");

    // Rows numbered 1..=5 of `[0, 5)` and 6..=9 of `[5, 9)`, flushed as two files.
    let schema = create_region_in_domain(&engine, source, &whole_domain).await;
    test_util::put_rows(
        &engine,
        source,
        Rows {
            schema: schema.clone(),
            rows: test_util::build_rows_for_key("1", 0, 5, 0),
        },
    )
    .await;
    test_util::flush_region(&engine, source, None).await;
    let kept_file = only_file(&engine, source);
    test_util::put_rows(
        &engine,
        source,
        Rows {
            schema,
            rows: test_util::build_rows_for_key("6", 5, 9, 0),
        },
    )
    .await;
    test_util::flush_region(&engine, source, None).await;
    let mut moved = files_of(&engine, source)
        .into_iter()
        .filter(|file| file.file_id != kept_file.file_id)
        .collect::<Vec<_>>();
    assert_eq!(1, moved.len(), "the second flush wrote one file");
    let moved = moved.pop().unwrap();

    // Before the repartition the whole domain is one piece, and the rows above 3 of both files
    // are delivered together.
    let before = piece_scan(source, vec![piece_shard(Some(whole.clone()), 3)], 0, 9);
    let before_rows = scan_row_sequences(&engine, source, before.clone()).await;
    assert_eq!(
        vec![
            (3000, 4),
            (4000, 5),
            (5000, 6),
            (6000, 7),
            (7000, 8),
            (8000, 9)
        ],
        before_rows,
        "the one domain delivers the rows of both halves above its single cursor"
    );
    let report = scan_piece_watermarks(&engine, source, before).await;
    assert_eq!(
        vec![PieceWatermark {
            scanned_region: source.as_u64(),
            creator: source.as_u64(),
            partition_expr: Some(whole.clone()),
            seq_h: 9,
        }],
        report,
        "the one domain reports the boundary the source committed"
    );

    let next = piece_scan(
        source,
        vec![piece_shard(Some(whole), watermark_of(&report, source))],
        0,
        9,
    );
    let rows = scan_row_sequences(&engine, source, next.clone()).await;
    assert!(
        rows.is_empty(),
        "the round started from the reported watermark of the one domain replays nothing, got \
         {rows:?}"
    );

    // The repartition: the source keeps its half, narrows its domain to it, and the other half's
    // file is adopted by the region that now owns it.
    detach_file(&engine, source, moved.clone());
    set_domain(&engine, source, &piece("0", "5"));
    create_region_in_domain(&engine, other, &piece("5", "9")).await;
    adopt_file(&engine, other, moved);

    // After the repartition the source reads its own half alone.
    let kept = piece_scan(source, vec![piece_shard(Some(left.clone()), 3)], 0, 9);
    let kept_rows = scan_row_sequences(&engine, source, kept.clone()).await;
    assert_eq!(
        vec![(3000, 4), (4000, 5)],
        kept_rows,
        "the source delivers the rows of the half it kept, above the same cursor"
    );
    let report = scan_piece_watermarks(&engine, source, kept).await;
    assert_eq!(
        vec![PieceWatermark {
            scanned_region: source.as_u64(),
            creator: source.as_u64(),
            partition_expr: Some(left.clone()),
            seq_h: 9,
        }],
        report,
        "the half the source kept reports the boundary the source committed, which narrowing its \
         domain did not change"
    );
    let next = piece_scan(
        source,
        vec![piece_shard(
            Some(left.clone()),
            watermark_of(&report, source),
        )],
        0,
        9,
    );
    let rows = scan_row_sequences(&engine, source, next.clone()).await;
    assert!(
        rows.is_empty(),
        "the round started from the watermark of the kept half replays nothing, got {rows:?}"
    );
    assert_eq!(
        vec![PieceWatermark {
            scanned_region: source.as_u64(),
            creator: source.as_u64(),
            partition_expr: Some(left),
            seq_h: 9,
        }],
        scan_piece_watermarks(&engine, source, next).await,
        "the narrowed domain states its terminal under its new expression"
    );

    // The region that owns the other half reads the adopted file in the clock of its creator.
    let given_up = piece_scan(source, vec![piece_shard(Some(right.clone()), 3)], 0, 0);
    let given_up_rows = scan_row_sequences(&engine, other, given_up.clone()).await;
    assert_eq!(
        vec![(5000, 6), (6000, 7), (7000, 8), (8000, 9)],
        given_up_rows,
        "the other half delivers the rows its creator numbered above the same cursor"
    );
    let report = scan_piece_watermarks(&engine, other, given_up).await;
    assert_eq!(
        vec![
            PieceWatermark {
                scanned_region: other.as_u64(),
                creator: source.as_u64(),
                partition_expr: Some(right.clone()),
                seq_h: 9,
            },
            PieceWatermark {
                scanned_region: other.as_u64(),
                creator: other.as_u64(),
                partition_expr: Some(right.clone()),
                seq_h: 0,
            },
        ],
        report,
        "the adopted half reports its rows in the clock of the region that allocated them, and \
         the new holder states the terminal of its own empty domain"
    );
    let next = piece_scan(
        source,
        vec![piece_shard(
            Some(right.clone()),
            watermark_of(&report, source),
        )],
        0,
        0,
    );
    let rows = scan_row_sequences(&engine, other, next.clone()).await;
    assert!(
        rows.is_empty(),
        "the round started from the reported watermark of the adopted half replays nothing, got \
         {rows:?}"
    );
    assert_eq!(
        vec![
            PieceWatermark {
                scanned_region: other.as_u64(),
                creator: source.as_u64(),
                partition_expr: Some(right.clone()),
                seq_h: 9,
            },
            PieceWatermark {
                scanned_region: other.as_u64(),
                creator: other.as_u64(),
                partition_expr: Some(right),
                seq_h: 0,
            },
        ],
        scan_piece_watermarks(&engine, other, next).await,
        "the round that read nothing new states the boundary the adopted file still ends at, and \
         the terminal of the new holder's own empty domain"
    );

    assert_eq!(
        before_rows,
        [kept_rows, given_up_rows].concat(),
        "the repartition moved the rows between the holders without losing or duplicating one"
    );
}

/// A round that states only the holder's own cursor says nothing about the numbers the holder's
/// file's creator allocated, so it cannot split that file into consumed and live rows: it fails
/// closed instead of delivering every row of it again.
#[tokio::test]
async fn test_split_round_refuses_a_missing_creator_cursor() {
    let mut env = TestEnv::with_prefix("test_split_round_missing_creator").await;
    let engine = env.create_engine(MitoConfig::default()).await;
    let creator = RegionId::new(1, 0);
    let holder = RegionId::new(1, 1);

    let schema = create_region_in_domain(&engine, creator, &piece("0", "5")).await;
    test_util::put_rows(
        &engine,
        creator,
        Rows {
            schema,
            rows: test_util::build_rows_for_key("1", 0, 9, 0),
        },
    )
    .await;
    test_util::flush_region(&engine, creator, None).await;
    let file = only_file(&engine, creator);

    create_region_in_domain(&engine, holder, &piece("0", "9")).await;
    adopt_file(&engine, holder, file);

    let err = scan_error(
        &engine,
        holder,
        piece_scan(
            holder,
            vec![piece_shard(Some(piece_identity("0", "9")), 0)],
            0,
            0,
        ),
    )
    .await;
    let Error::SequenceRangeUnsupported {
        region_id, reason, ..
    } = &err
    else {
        panic!("an adopted file without a cursor of its creator must fail the read, got {err}");
    };
    assert_eq!(holder, *region_id);
    assert!(
        reason.contains("has no cursor of its creator region"),
        "the read refuses the adopted file for its missing creator cursor, not for its proof: \
         {reason}"
    );
}

/// The sequence `region` itself has committed: the `H` a round bounds its own domain with.
fn committed_sequence(engine: &MitoEngine, region: RegionId) -> u64 {
    engine.get_region(region).unwrap().find_committed_sequence()
}

/// The greatest sequence `report` states for the numbers `creator` allocated.
fn watermark_of(report: &[PieceWatermark], creator: RegionId) -> u64 {
    report
        .iter()
        .find(|watermark| watermark.creator == creator.as_u64())
        .unwrap_or_else(|| panic!("the report states no watermark of {creator}"))
        .seq_h
}

/// The greatest sequence `report` states for the numbers `creator` allocated under the piece
/// `partition_expr`.
fn watermark_of_piece(report: &[PieceWatermark], creator: RegionId, partition_expr: &str) -> u64 {
    report
        .iter()
        .find(|watermark| {
            watermark.creator == creator.as_u64()
                && watermark.partition_expr.as_deref() == Some(partition_expr)
        })
        .unwrap_or_else(|| {
            panic!("the report states no watermark of {creator} under {partition_expr}")
        })
        .seq_h
}

/// Adopts `file` of another region into `region`'s version, the way a repartition move leaves it:
/// the bytes stay where their creator wrote them and the holder references them.
fn adopt_file(engine: &MitoEngine, region: RegionId, file: FileMeta) {
    let region_handle = engine.get_region(region).unwrap();
    let version = region_handle.version_control.current().version;
    let version = VersionBuilder::from_version(version)
        .add_files(Arc::new(NoopFilePurger), std::iter::once(file))
        .build();
    region_handle
        .version_control
        .overwrite_current(Arc::new(version));
}

/// Leaves `region` holding every file it held except `moved`: the bytes stay where their creator
/// wrote them and the region no longer references them, without the physical deletion a version
/// that drops a file would schedule.
fn detach_file(engine: &MitoEngine, region: RegionId, moved: FileMeta) {
    let region_handle = engine.get_region(region).unwrap();
    let version = region_handle.version_control.current().version;
    let kept = files_of(engine, region)
        .into_iter()
        .filter(|file| file.file_id != moved.file_id);
    let version = VersionBuilder::from_version(version)
        .clear_files()
        .add_files(Arc::new(NoopFilePurger), kept)
        .build();
    region_handle
        .version_control
        .overwrite_current(Arc::new(version));
}

/// Rewrites the domain `region` holds, the way a repartition narrows a region to its half.
fn set_domain(engine: &MitoEngine, region: RegionId, domain: &PartitionExpr) {
    let region_handle = engine.get_region(region).unwrap();
    let version = region_handle.version_control.current().version;
    let mut metadata = (*version.metadata).clone();
    metadata.partition_expr = Some(domain.as_json_str().unwrap());
    let version = VersionBuilder::from_version(version)
        .metadata(Arc::new(metadata))
        .build();
    region_handle
        .version_control
        .overwrite_current(Arc::new(version));
}

/// Rewrites the metadata of every file of `region`, leaving the bytes the reader decodes those of
/// a real flushed SST.
fn rewrite_file_meta(engine: &MitoEngine, region: RegionId, rewrite: impl Fn(&mut FileMeta)) {
    let region_handle = engine.get_region(region).unwrap();
    let version = region_handle.version_control.current().version;
    let files = version
        .ssts
        .levels()
        .iter()
        .flat_map(|level| level.files())
        .map(|file| {
            let mut meta = file.meta_ref().clone();
            rewrite(&mut meta);
            meta
        })
        .collect::<Vec<_>>();
    assert!(
        !files.is_empty(),
        "the region must have flushed a file for its metadata to be rewritten"
    );
    let version = VersionBuilder::from_version(version)
        .clear_files()
        .add_files(Arc::new(NoopFilePurger), files.into_iter())
        .build();
    region_handle
        .version_control
        .overwrite_current(Arc::new(version));
}

/// Stamps a substitution bound on each file of `region` to exercise the reader against real SST
/// rows.
fn prove_substituted_cut(engine: &MitoEngine, region: RegionId, cut: u64, barrier: Option<u64>) {
    rewrite_file_meta(engine, region, |meta| {
        meta.row_sequence_provenance = Some(RowSequenceProvenance::SubstitutedUpTo { cut });
        if let Some(barrier) = barrier {
            meta.sequence = NonZeroU64::new(barrier);
        }
    });
}

/// Removes whatever proof of per-row numbering every file of `region` states, so a read meets a
/// file whose bytes cannot be bounded: the encoding a legacy import or a pre-option flush leaves.
pub(crate) fn withdraw_row_sequence_proof(engine: &MitoEngine, region: RegionId) {
    rewrite_file_meta(engine, region, |meta| {
        meta.row_sequence_provenance = None;
    });
}

/// A file that states a substitution bound is refused, and the refusal names the file, its cut and
/// the range it could not serve. An ordinary read of the same file keeps every row: only the exact
/// read lost the ability to decide which of its rows a cursor already consumed.
#[tokio::test]
async fn test_piece_scan_refuses_a_file_that_states_a_substituted_cut() {
    let mut env = TestEnv::with_prefix("test_piece_scan_refuses_substituted_rows").await;
    let engine = env.create_engine(MitoConfig::default()).await;
    let region = RegionId::new(1, 1);

    let schema = create_region(&engine, region, "primary_key").await;
    test_util::put_rows(
        &engine,
        region,
        Rows {
            schema,
            // Five rows of the series `1`, numbered 1..=5, timestamped 1000..=5000.
            rows: test_util::build_rows_for_key("1", 1, 6, 0),
        },
    )
    .await;
    test_util::flush_region(&engine, region, None).await;
    let file = only_file(&engine, region);
    prove_substituted_cut(&engine, region, 3, None);

    let err = scan_error(
        &engine,
        region,
        piece_scan(region, vec![piece_cursor("0", "9", 0)], 0, 20),
    )
    .await;
    let Error::SequenceRangeUnsupported {
        region_id, reason, ..
    } = &err
    else {
        panic!("an exact read of a substituted file must be refused, got {err}");
    };
    assert_eq!(region, *region_id);
    assert!(
        reason.contains(&file.file_id.to_string())
            && reason.contains("up to 3")
            && reason.contains("1000::Millisecond")
            && reason.contains("5000::Millisecond"),
        "the refusal names the file, its cut and the range it could not serve: {reason}"
    );

    // An ordinary read compares no row's number, so it delivers every row of the refused file.
    let mut seen = scan_row_sequences(&engine, region, legacy_scan(0, 20))
        .await
        .into_iter()
        .map(|(timestamp, _)| timestamp)
        .collect::<Vec<_>>();
    seen.sort_unstable();
    assert_eq!(
        vec![1_000, 2_000, 3_000, 4_000, 5_000],
        seen,
        "a normal read still sees every row of the refused file"
    );
}

/// A cut of zero states that the column carries no per-row numbering at all, so it is the widest
/// statement a file can make and the exact read is refused for it like for any other bound: the
/// rows it covers are exactly the ones no cursor can account for.
#[tokio::test]
async fn test_piece_scan_refuses_a_zero_cut() {
    let mut env = TestEnv::with_prefix("test_piece_scan_refuses_a_zero_cut").await;
    let engine = env.create_engine(MitoConfig::default()).await;
    let region = RegionId::new(1, 1);

    let schema = create_region(&engine, region, "primary_key").await;
    test_util::put_rows(
        &engine,
        region,
        Rows {
            schema,
            rows: test_util::build_rows_for_key("1", 0, 5, 0),
        },
    )
    .await;
    test_util::flush_region(&engine, region, None).await;
    let file = only_file(&engine, region);
    prove_substituted_cut(&engine, region, 0, None);

    let err = scan_error(
        &engine,
        region,
        piece_scan(region, vec![piece_cursor("0", "9", 0)], 0, 20),
    )
    .await;
    let Error::SequenceRangeUnsupported { reason, .. } = &err else {
        panic!("a zero cut must fail closed like any other substitution bound, got {err}");
    };
    assert!(
        reason.contains(&file.file_id.to_string()) && reason.contains("up to 0"),
        "the refusal names the file and its cut: {reason}"
    );
}

/// The proof of a file of this region decides the read: a file that states no bound at all is
/// refused on the same gate as a substituted one, and a read that did not opt in keeps its rows.
#[tokio::test]
async fn test_piece_scan_refuses_an_unproved_file_and_a_legacy_read_keeps_it() {
    let mut env = TestEnv::with_prefix("test_piece_scan_unproved_file").await;
    let engine = env.create_engine(MitoConfig::default()).await;
    let region = RegionId::new(1, 1);

    let schema = create_region(&engine, region, "primary_key").await;
    test_util::put_rows(
        &engine,
        region,
        Rows {
            schema,
            rows: test_util::build_rows_for_key("1", 1, 6, 0),
        },
    )
    .await;
    test_util::flush_region(&engine, region, None).await;
    withdraw_row_sequence_proof(&engine, region);

    let err = scan_error(
        &engine,
        region,
        piece_scan(region, vec![piece_cursor("0", "9", 0)], 0, 20),
    )
    .await;
    assert!(
        matches!(err, Error::SequenceRangeUnsupported { .. }),
        "a file with no proof fails closed: {err}"
    );

    let seen = scan_row_sequences(&engine, region, legacy_scan(0, 20)).await;
    assert_eq!(
        5,
        seen.len(),
        "an ordinary read keeps every row of a file it cannot bound"
    );
}

/// The one file the region holds after a flush.
fn only_file(engine: &MitoEngine, region: RegionId) -> FileMeta {
    let mut files = files_of(engine, region);
    assert_eq!(1, files.len(), "the flush wrote exactly one file");
    files.pop().unwrap()
}

/// Every file the region holds.
fn files_of(engine: &MitoEngine, region: RegionId) -> Vec<FileMeta> {
    let region = engine.get_region(region).unwrap();
    region
        .version()
        .ssts
        .levels()
        .iter()
        .flat_map(|level| level.files())
        .map(|file| file.meta_ref().clone())
        .collect()
}

/// A fenced piece that asks for rows above the read's own snapshot cannot be signed by this
/// holder: capping it at the snapshot would state a shorter range as read to its end.
#[tokio::test]
async fn test_fenced_piece_scan_refuses_an_own_piece_above_the_snapshot() {
    let mut env = TestEnv::with_prefix("test_fenced_own_piece_above_snapshot").await;
    let engine = env.create_engine(MitoConfig::default()).await;
    let region = RegionId::new(1, 1);

    let schema = create_region(&engine, region, "primary_key").await;
    test_util::put_rows(
        &engine,
        region,
        Rows {
            schema,
            rows: test_util::build_rows_for_key("1", 0, 10, 0),
        },
    )
    .await;
    test_util::flush_region(&engine, region, None).await;

    // The read's own snapshot is 6, while the piece was fenced up to 7.
    let err = scan_error(
        &engine,
        region,
        fenced_piece_scan([(region, vec![whole_domain_shard(4).with_until(7)])], 0, 6),
    )
    .await;
    assert!(
        matches!(err, Error::SequenceRangeUnsupported { .. }),
        "a piece above the snapshot must fail the read: {err}"
    );
    assert!(
        err.to_string().contains("asks for rows up to 7"),
        "the refusal names the range it could not sign: {err}"
    );
}

/// A fenced read states its own numbering among its pieces, and every piece states an upper
/// bound; a request that leaves either out has no piece to read its own rows against.
#[tokio::test]
async fn test_fenced_piece_scan_requires_its_own_piece_and_upper_bounds() {
    let mut env = TestEnv::with_prefix("test_fenced_own_piece_required").await;
    let engine = env.create_engine(MitoConfig::default()).await;
    let region = RegionId::new(1, 1);
    let creator = RegionId::new(1, 0);

    let schema = create_region(&engine, region, "primary_key").await;
    test_util::put_rows(
        &engine,
        region,
        Rows {
            schema,
            rows: test_util::build_rows_for_key("1", 0, 3, 0),
        },
    )
    .await;
    test_util::flush_region(&engine, region, None).await;

    let err = scan_error(
        &engine,
        region,
        fenced_piece_scan(
            [(creator, vec![whole_domain_shard(0).with_until(2)])],
            0,
            10,
        ),
    )
    .await;
    assert!(
        matches!(err, Error::InvalidRequest { .. }),
        "a fenced read without its own piece must be refused: {err}"
    );
    assert!(err.to_string().contains("own numbering"), "{err}");

    let err = scan_error(
        &engine,
        region,
        fenced_piece_scan([(region, vec![whole_domain_shard(0)])], 0, 10),
    )
    .await;
    assert!(
        matches!(err, Error::InvalidRequest { .. }),
        "a fenced piece without an upper bound must be refused: {err}"
    );
    assert!(err.to_string().contains("no upper bound"), "{err}");
}

/// A memtable holds rows of several pieces under one floor, so a fenced read decides every row
/// against the piece its expression selects before it delivers it: a row of the piece fenced to
/// `(4, 5]` that sits at 6 is not delivered because another piece's range reaches it. Both fences
/// are still read to their end, and both say so.
#[tokio::test]
async fn test_fenced_piece_scan_filters_own_memtable_rows_by_their_piece() {
    let mut env = TestEnv::with_prefix("test_fenced_memtable_pieces").await;
    let engine = env.create_engine(MitoConfig::default()).await;
    let region = RegionId::new(1, 1);
    let left = piece_identity("0", "5");
    let right = piece_identity("5", "9");

    let schema = create_region_in_domain(&engine, region, &piece("0", "9")).await;
    let mut rows = test_util::build_rows_for_key("1", 0, 7, 0);
    rows.extend(test_util::build_rows_for_key("6", 7, 10, 0));
    test_util::put_rows(&engine, region, Rows { schema, rows }).await;

    let request = fenced_piece_scan(
        [(
            region,
            vec![
                piece_shard(Some(left.clone()), 4).with_until(5),
                piece_shard(Some(right.clone()), 4).with_until(7),
            ],
        )],
        0,
        10,
    );
    let rows = scan_row_sequences(&engine, region, request.clone()).await;
    assert_eq!(
        vec![(4000, 5)],
        rows,
        "only the row of the piece fenced to (4, 5] is owed: the rows 6 and 7 of the same \
         expression sit above its bound, and the rows of the other piece above theirs"
    );

    assert_eq!(
        vec![
            PieceWatermark {
                scanned_region: region.as_u64(),
                creator: region.as_u64(),
                partition_expr: Some(left),
                seq_h: 5,
            },
            PieceWatermark {
                scanned_region: region.as_u64(),
                creator: region.as_u64(),
                partition_expr: Some(right),
                seq_h: 7,
            },
        ],
        scan_piece_watermarks(&engine, region, request).await,
        "both fenced pieces state the fence they were read to, whether or not a row of them was \
         owed"
    );
}

/// A fenced read is planned over the domains its pieces name, so a row of this region's own
/// numbering that no fenced piece selects cannot exist: the row of a series outside every piece
/// is a piece selection that leaves the region's domain uncovered, refused before it opens.
#[tokio::test]
async fn test_fenced_piece_scan_refuses_a_hole_in_its_domain() {
    let mut env = TestEnv::with_prefix("test_fenced_unattributed_row").await;
    let engine = env.create_engine(MitoConfig::default()).await;
    let region = RegionId::new(1, 1);
    let left = piece_identity("0", "5");

    let schema = create_region(&engine, region, "primary_key").await;
    let mut rows = test_util::build_rows_for_key("1", 0, 3, 0);
    rows.extend(test_util::build_rows_for_key("6", 3, 4, 0));
    test_util::put_rows(&engine, region, Rows { schema, rows }).await;

    let err = scan_open_error(
        &engine,
        region,
        fenced_piece_scan(
            [(region, vec![piece_shard(Some(left), 0).with_until(4)])],
            0,
            4,
        ),
    )
    .await;
    assert!(
        matches!(err, Error::InvalidRequest { .. }),
        "a fenced read whose pieces leave its domain uncovered must be refused: {err}"
    );
    assert!(
        err.to_string().contains("do not cover"),
        "the refusal names the uncovered domain: {err}"
    );
}

/// The same refusal after a flush, and the same reason: the request is refused as a request, so
/// neither the memtable it would have read nor the file that replaced it can deliver a row no
/// piece selects.
#[tokio::test]
async fn test_fenced_piece_scan_refuses_a_hole_in_its_domain_once_flushed() {
    let mut env = TestEnv::with_prefix("test_fenced_unattributed_row_flushed").await;
    let engine = env.create_engine(MitoConfig::default()).await;
    let region = RegionId::new(1, 1);
    let left = piece_identity("0", "5");

    let schema = create_region(&engine, region, "primary_key").await;
    let mut rows = test_util::build_rows_for_key("1", 0, 3, 0);
    rows.extend(test_util::build_rows_for_key("6", 3, 4, 0));
    test_util::put_rows(&engine, region, Rows { schema, rows }).await;

    let request = fenced_piece_scan(
        [(region, vec![piece_shard(Some(left), 0).with_until(4)])],
        0,
        4,
    );
    let err = scan_open_error(&engine, region, request.clone()).await;
    assert!(
        matches!(err, Error::InvalidRequest { .. }),
        "the request over the memtable is refused: {err}"
    );
    let memtable_reason = err.to_string();
    assert!(memtable_reason.contains("do not cover"), "{err}");

    test_util::flush_region(&engine, region, None).await;

    let err = scan_open_error(&engine, region, request).await;
    assert!(
        matches!(err, Error::InvalidRequest { .. }),
        "the same request over the file is refused: {err}"
    );
    assert_eq!(
        memtable_reason,
        err.to_string(),
        "the two sides of the flush refuse for one reason, not each in their own way"
    );
}

/// A fenced piece that owes no row still states the bound it was read to, not the snapshot above
/// that bound: a consumer filing the report as its next cursor would otherwise state a range
/// above the fence it asked for.
///
/// The fence has to be one the region can prove it reached: the rows it names exist, and the
/// piece owes none of them because they are below its own floor.
#[tokio::test]
async fn test_fenced_piece_scan_reports_an_empty_own_piece_at_its_fence() {
    let mut env = TestEnv::with_prefix("test_fenced_empty_own_piece").await;
    let engine = env.create_engine(MitoConfig::default()).await;
    let region = RegionId::new(1, 1);

    let schema = create_region(&engine, region, "primary_key").await;
    test_util::put_rows(
        &engine,
        region,
        Rows {
            schema,
            // Rows numbered 1..=6, all below the piece's own floor.
            rows: test_util::build_rows_for_key("1", 0, 6, 0),
        },
    )
    .await;
    test_util::flush_region(&engine, region, None).await;

    // The piece is fenced to `(5, 5]` and owes nothing, while the read's snapshot is 10.
    let request = fenced_piece_scan([(region, vec![whole_domain_shard(5).with_until(5)])], 0, 10);
    let rows = scan_row_sequences(&engine, region, request.clone()).await;
    assert!(
        rows.is_empty(),
        "a piece fenced to (5, 5] owes no row, got {rows:?}"
    );

    assert_eq!(
        vec![PieceWatermark {
            scanned_region: region.as_u64(),
            creator: region.as_u64(),
            partition_expr: None,
            seq_h: 5,
        }],
        scan_piece_watermarks(&engine, region, request).await,
        "an empty fenced piece states the fence it was read to, not the snapshot above it"
    );
}

/// A fence names rows the region allocated, so a fenced read whose bound sits above the region's
/// committed sequence states a range the region has not written yet. Reporting the piece as read
/// to that bound would file a cursor ahead of the region, and the rows committed into it later
/// would be skipped. The request is refused instead of signing it.
#[tokio::test]
async fn test_fenced_piece_scan_refuses_a_fence_above_the_committed_sequence() {
    let mut env = TestEnv::with_prefix("test_fenced_fence_above_committed").await;
    let engine = env.create_engine(MitoConfig::default()).await;
    let region = RegionId::new(1, 1);

    let schema = create_region(&engine, region, "primary_key").await;
    // The region commits the numbers 1..=3.
    test_util::put_rows(
        &engine,
        region,
        Rows {
            schema,
            rows: test_util::build_rows_for_key("1", 0, 3, 0),
        },
    )
    .await;

    let err = scan_open_error(
        &engine,
        region,
        fenced_piece_scan([(region, vec![whole_domain_shard(3).with_until(8)])], 0, 10),
    )
    .await;
    assert!(
        matches!(err, Error::SequenceRangeUnsupported { .. }),
        "a fence above the committed sequence must be refused: {err}"
    );
    assert!(
        err.to_string().contains("committed sequence"),
        "the refusal names the sequence the region reached: {err}"
    );
}

/// Two fences of one region that end at different sequences are two pieces with two bounds: each
/// states its own, which is what the round completed it at, and neither is folded into one figure
/// for the domain that would sign one of them above the range it was fenced to.
#[tokio::test]
async fn test_fenced_piece_scan_states_each_fence_of_uneven_fences() {
    let mut env = TestEnv::with_prefix("test_fenced_uneven_fences").await;
    let engine = env.create_engine(MitoConfig::default()).await;
    let region = RegionId::new(1, 1);
    let left = piece_identity("0", "5");
    let right = piece_identity("5", "9");

    let schema = create_region_in_domain(&engine, region, &piece("0", "9")).await;
    // Seven rows of the right piece, numbered 1..=7: both fences owe none of them.
    test_util::put_rows(
        &engine,
        region,
        Rows {
            schema,
            rows: test_util::build_rows_for_key("6", 0, 7, 0),
        },
    )
    .await;

    let request = fenced_piece_scan(
        [(
            region,
            vec![
                piece_shard(Some(left), 3).with_until(5),
                piece_shard(Some(right), 7).with_until(7),
            ],
        )],
        0,
        10,
    );
    let rows = scan_row_sequences(&engine, region, request.clone()).await;
    assert!(rows.is_empty(), "no fence reaches a row, got {rows:?}");

    assert_eq!(
        vec![
            PieceWatermark {
                scanned_region: region.as_u64(),
                creator: region.as_u64(),
                partition_expr: Some(piece_identity("0", "5")),
                seq_h: 5,
            },
            PieceWatermark {
                scanned_region: region.as_u64(),
                creator: region.as_u64(),
                partition_expr: Some(piece_identity("5", "9")),
                seq_h: 7,
            },
        ],
        scan_piece_watermarks(&engine, region, request).await,
        "each fenced piece states the fence it was read to, even though neither owes a row"
    );
}

/// A piece of this region's own numbering that would end below the cursor it starts at asks for a
/// range that owes no row: the request is refused as inverted rather than read as an empty piece,
/// even when the round's own upper bound is the figure that puts it there.
#[tokio::test]
async fn test_piece_scan_refuses_an_own_bound_below_its_cursor() {
    let mut env = TestEnv::with_prefix("test_piece_scan_own_bound_below_cursor").await;
    let engine = env.create_engine(MitoConfig::default()).await;
    let region = RegionId::new(1, 1);

    let schema = create_region(&engine, region, "primary_key").await;
    test_util::put_rows(
        &engine,
        region,
        Rows {
            schema,
            rows: test_util::build_rows_for_key("1", 0, 3, 0),
        },
    )
    .await;

    // Consumed up to 3, read up to 0: the piece would end where it starts *and* behind it.
    let err = scan_open_error(
        &engine,
        region,
        piece_scan(region, vec![whole_domain_shard(3)], 3, 0),
    )
    .await;
    assert!(
        matches!(err, Error::InvalidRequest { .. }),
        "a piece that ends below its own cursor must be refused: {err}"
    );
    assert!(
        err.to_string().contains("below its own cursor"),
        "the refusal names the reversed range: {err}"
    );
}

/// A full round names the pieces it dispatches and reads every row its filters select, including
/// the rows below a piece's cursor: the report states each piece at the bound it was given, never
/// at a narrower figure taken from what the region had committed when it was read.
#[tokio::test]
async fn test_full_round_reads_rows_below_a_piece_cursor() {
    let mut env = TestEnv::with_prefix("test_full_round_below_cursor").await;
    let engine = env.create_engine(MitoConfig::default()).await;
    let region = RegionId::new(1, 1);
    let left = piece_identity("0", "5");
    let right = piece_identity("5", "9");

    let schema = create_region_in_domain(&engine, region, &piece("0", "9")).await;
    put_two_pieces(&engine, region, &schema).await;
    test_util::flush_region(&engine, region, None).await;

    // The rows numbered 1..=6, every one of them at or below the cursor of its own piece.
    let request = ScanRequest {
        read_row_sequence: true,
        snapshot_on_scan: true,
        creator_cursor_shards: Some(Arc::new(grouped([(
            region,
            vec![
                piece_shard(Some(left.clone()), 5).with_until(9),
                piece_shard(Some(right.clone()), 6).with_until(9),
            ],
        )]))),
        ..Default::default()
    };
    let rows = scan_row_sequences(&engine, region, request.clone()).await;
    assert_eq!(
        vec![
            (0, 1),
            (1000, 2),
            (2000, 3),
            (3000, 4),
            (4000, 5),
            (5000, 6)
        ],
        rows,
        "a full round reads every row its filters select, whatever its pieces consumed"
    );

    assert_eq!(
        vec![
            PieceWatermark {
                scanned_region: region.as_u64(),
                creator: region.as_u64(),
                partition_expr: Some(left),
                seq_h: 9,
            },
            PieceWatermark {
                scanned_region: region.as_u64(),
                creator: region.as_u64(),
                partition_expr: Some(right),
                seq_h: 9,
            },
        ],
        scan_piece_watermarks(&engine, region, request).await,
        "both pieces state the bound the round dispatched them at, whether or not a row below it \
         was returned: a stated bound is never rewritten to a narrower one"
    );
}

/// A round names every piece of a creator that retired here, and states every one of them at the
/// boundary its file proves: a piece the caller already consumed past that boundary is stated at
/// the file's own figure, not lifted to the cursor the caller gave, because the report states what
/// the round read rather than what the caller had read before it.
#[tokio::test]
async fn test_full_round_states_each_piece_of_a_retired_creator_at_its_file() {
    let mut env = TestEnv::with_prefix("test_full_round_retired_creator").await;
    let engine = env.create_engine(MitoConfig::default()).await;
    let holder = RegionId::new(1, 1);
    let creator = RegionId::new(1, 0);
    let domain = piece("0", "10");
    let left = piece_identity("0", "5");
    let right = piece_identity("5", "10");

    // Six rows the creator wrote under its whole domain before it left for the holder.
    let schema = create_region_in_domain(&engine, creator, &domain).await;
    test_util::put_rows(
        &engine,
        creator,
        Rows {
            schema,
            rows: test_util::build_rows_for_key("1", 0, 6, 0),
        },
    )
    .await;
    test_util::flush_region(&engine, creator, None).await;

    create_region_in_domain(&engine, holder, &domain).await;
    adopt_file(&engine, holder, only_file(&engine, creator));

    let round = |seq: u64| {
        piece_scan_creators(
            [(
                creator,
                vec![
                    piece_shard(Some(left.clone()), seq),
                    piece_shard(Some(right.clone()), seq),
                ],
            )],
            0,
            0,
        )
    };
    let pieces_of = |report: &[PieceWatermark]| -> Vec<PieceWatermark> {
        report
            .iter()
            .filter(|watermark| watermark.creator == creator.as_u64())
            .cloned()
            .collect()
    };

    // Both pieces were consumed up to 10, while the file they come from states 6.
    let request = round(10);
    let rows = scan_row_sequences(&engine, holder, request.clone()).await;
    assert!(
        rows.is_empty(),
        "the round reads no row above either cursor, got {rows:?}"
    );
    assert_eq!(
        vec![
            PieceWatermark {
                scanned_region: holder.as_u64(),
                creator: creator.as_u64(),
                partition_expr: Some(left.clone()),
                seq_h: 6,
            },
            PieceWatermark {
                scanned_region: holder.as_u64(),
                creator: creator.as_u64(),
                partition_expr: Some(right.clone()),
                seq_h: 6,
            },
        ],
        pieces_of(&scan_piece_watermarks(&engine, holder, request).await),
        "a piece is stated at the boundary its file proves, never lifted to the cursor the caller \
         gave: the cursor says what was consumed before, not what this round read"
    );

    // Both pieces were consumed up to 3, below what the file states.
    let request = round(3);
    let rows = scan_row_sequences(&engine, holder, request.clone()).await;
    assert_eq!(
        vec![(3000, 4), (4000, 5), (5000, 6)],
        rows,
        "a full round reads every row above a piece's cursor, whatever the cursor is"
    );
    assert_eq!(
        vec![
            PieceWatermark {
                scanned_region: holder.as_u64(),
                creator: creator.as_u64(),
                partition_expr: Some(left),
                seq_h: 6,
            },
            PieceWatermark {
                scanned_region: holder.as_u64(),
                creator: creator.as_u64(),
                partition_expr: Some(right),
                seq_h: 6,
            },
        ],
        pieces_of(&scan_piece_watermarks(&engine, holder, request).await),
        "a bound above the cursor of its piece advances it to what the file proves"
    );
}

/// A region that holds no file of another creator states nothing of the pieces the request names
/// of that creator, not even at the cursor the request gave: it read no row of them, which is not
/// the same statement as reading them to their cursors.
#[tokio::test]
async fn test_full_round_states_no_piece_of_a_creator_it_holds_nothing_of() {
    let mut env = TestEnv::with_prefix("test_full_round_absent_creator").await;
    let engine = env.create_engine(MitoConfig::default()).await;
    let holder = RegionId::new(1, 1);
    let creator = RegionId::new(1, 0);
    let left = piece_identity("0", "5");
    let right = piece_identity("5", "10");

    // Two rows of the holder's own numbering and not one file of the named creator.
    let schema = create_region(&engine, holder, "primary_key").await;
    test_util::put_rows(
        &engine,
        holder,
        Rows {
            schema,
            rows: test_util::build_rows_for_key("1", 0, 2, 0),
        },
    )
    .await;

    let request = piece_scan_creators(
        [(
            creator,
            vec![piece_shard(Some(left), 0), piece_shard(Some(right), 0)],
        )],
        0,
        20,
    );
    assert_eq!(
        vec![(0, 1), (1000, 2)],
        scan_row_sequences(&engine, holder, request.clone()).await,
        "the round reads the rows of this region's own numbering"
    );

    let report = scan_piece_watermarks(&engine, holder, request).await;
    assert!(
        report
            .iter()
            .all(|watermark| watermark.creator != creator.as_u64()),
        "a region that holds no file of the creator states no piece of it, even at the cursor the \
         request gave: {report:?}"
    );
    assert!(
        report
            .iter()
            .any(|watermark| watermark.creator == holder.as_u64()),
        "the holder still states its own domain, which it read: {report:?}"
    );
}

/// A region that holds a file of another creator states a piece of it only from what the round
/// read: when the round's filters prune every row group of that file away, no footer proves the
/// boundary its rows sit below, so the piece is left out of the report. The cursor the caller gave
/// is what it had consumed before the round, never what the round read, so it is no substitute for
/// the missing proof.
#[tokio::test]
async fn test_full_round_states_no_piece_it_read_no_footer_for() {
    let mut env = TestEnv::with_prefix("test_full_round_unread_footer").await;
    let engine = env.create_engine(MitoConfig::default()).await;
    let holder = RegionId::new(1, 1);
    let creator = RegionId::new(1, 0);
    let domain = piece("0", "10");
    let left = piece_identity("0", "5");
    let right = piece_identity("5", "10");

    let schema = create_region_in_domain(&engine, creator, &domain).await;
    test_util::put_rows(
        &engine,
        creator,
        Rows {
            schema,
            rows: test_util::build_rows_for_key("1", 0, 6, 0),
        },
    )
    .await;
    test_util::flush_region(&engine, creator, None).await;

    create_region_in_domain(&engine, holder, &domain).await;
    adopt_file(&engine, holder, only_file(&engine, creator));

    let round = || {
        piece_scan_creators(
            [(
                creator,
                vec![
                    piece_shard(Some(left.clone()), 3),
                    piece_shard(Some(right.clone()), 3),
                ],
            )],
            0,
            20,
        )
    };
    let pieces_of = |report: &[PieceWatermark]| -> Vec<PieceWatermark> {
        report
            .iter()
            .filter(|watermark| watermark.creator == creator.as_u64())
            .cloned()
            .collect()
    };

    // Reading the file proves the boundary its numbers end at.
    assert_eq!(
        vec![
            PieceWatermark {
                scanned_region: holder.as_u64(),
                creator: creator.as_u64(),
                partition_expr: Some(left.clone()),
                seq_h: 6,
            },
            PieceWatermark {
                scanned_region: holder.as_u64(),
                creator: creator.as_u64(),
                partition_expr: Some(right.clone()),
                seq_h: 6,
            },
        ],
        pieces_of(&scan_piece_watermarks(&engine, holder, round()).await),
        "a file this round opened states the boundary of the pieces it holds"
    );

    // A predicate outside the tag the file holds prunes every row group of it, so this round
    // opens no footer of the creator and proves no boundary of either piece.
    let mut request = round();
    request.filters = vec![col("tag_0").eq(lit("absent"))];
    assert!(
        scan_row_sequences(&engine, holder, request.clone())
            .await
            .is_empty(),
        "the predicate selects no row of the file"
    );
    let report = scan_piece_watermarks(&engine, holder, request).await;
    assert_eq!(
        Vec::<PieceWatermark>::new(),
        pieces_of(&report),
        "a piece this region holds but proves no boundary for is not stated at all: stating it at \
         the cursor it was given would sign the range above that cursor as read"
    );
    assert!(
        report
            .iter()
            .any(|watermark| watermark.creator == holder.as_u64()),
        "the holder still states its own domain, which it read: {report:?}"
    );
}

/// A shard states the region that allocated the numbers it bounds, and the map groups shards by
/// that region: a map that says both differently bounds no row, so it is refused as a request.
#[tokio::test]
async fn test_piece_scan_refuses_a_shard_of_another_creator_than_its_group() {
    let mut env = TestEnv::with_prefix("test_piece_scan_creator_mismatch").await;
    let engine = env.create_engine(MitoConfig::default()).await;
    let region = RegionId::new(1, 1);
    let other = RegionId::new(1, 2);

    let schema = create_region(&engine, region, "primary_key").await;
    test_util::put_rows(
        &engine,
        region,
        Rows {
            schema,
            rows: test_util::build_rows_for_key("1", 0, 2, 0),
        },
    )
    .await;

    let mut request = piece_scan(region, vec![whole_domain_shard(0)], 0, 10);
    request.creator_cursor_shards = Some(Arc::new(BTreeMap::from([(
        region.as_u64(),
        vec![CursorShard::whole_domain(other.as_u64(), 0)],
    )])));
    let err = scan_open_error(&engine, region, request).await;
    assert!(
        matches!(err, Error::InvalidRequest { .. }),
        "a shard filed under a region it does not state must be refused: {err}"
    );
    assert!(
        err.to_string().contains("states region"),
        "the refusal names the disagreement: {err}"
    );
}

/// An entry that holds no piece states no piece, whatever the other groups hold: a fenced read of
/// a region with no piece of its own numbering has no piece to read its own rows against.
#[tokio::test]
async fn test_fenced_piece_scan_refuses_an_empty_own_group() {
    let mut env = TestEnv::with_prefix("test_fenced_empty_own_group").await;
    let engine = env.create_engine(MitoConfig::default()).await;
    let region = RegionId::new(1, 1);
    let creator = RegionId::new(1, 2);

    let schema = create_region(&engine, region, "primary_key").await;
    let request = || {
        let mut request = fenced_piece_scan(
            [(creator, vec![whole_domain_shard(0).with_until(2)])],
            0,
            10,
        );
        request.creator_cursor_shards = Some(Arc::new(BTreeMap::from([
            (region.as_u64(), Vec::new()),
            (
                creator.as_u64(),
                vec![CursorShard::whole_domain(creator.as_u64(), 0).with_until(2)],
            ),
        ])));
        request
    };

    // An empty region: no source at all.
    let err = scan_open_error(&engine, region, request()).await;
    assert!(
        matches!(err, Error::InvalidRequest { .. }),
        "a fenced read whose own entry holds no piece is refused: {err}"
    );
    assert!(err.to_string().contains("own numbering"), "{err}");

    // The same request over a memtable.
    test_util::put_rows(
        &engine,
        region,
        Rows {
            schema: schema.clone(),
            rows: test_util::build_rows_for_key("1", 0, 2, 0),
        },
    )
    .await;
    let err = scan_open_error(&engine, region, request()).await;
    assert!(
        matches!(err, Error::InvalidRequest { .. }),
        "the memtable side refuses it the same way: {err}"
    );
    assert!(err.to_string().contains("own numbering"), "{err}");

    // And after the memtable was flushed into a file.
    test_util::flush_region(&engine, region, None).await;
    let err = scan_open_error(&engine, region, request()).await;
    assert!(
        matches!(err, Error::InvalidRequest { .. }),
        "the file side refuses it the same way: {err}"
    );
    assert!(err.to_string().contains("own numbering"), "{err}");
}
