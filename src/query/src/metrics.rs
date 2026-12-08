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

use std::collections::{BTreeMap, BTreeSet};
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use common_recordbatch::adapter::{PieceRelation, PieceWatermark, RecordBatchMetrics};
use common_recordbatch::{OrderOption, RecordBatch, RecordBatchStream, SendableRecordBatchStream};
use common_telemetry::warn;
use datafusion::physical_plan::ExecutionPlan;
use datatypes::schema::SchemaRef;
use futures::Stream;
use futures_util::ready;
use lazy_static::lazy_static;
use prometheus::*;
use session::context::QueryContextRef;

use crate::dist_plan::MergeScanExec;
use crate::error::Result;
use crate::options::FlowQueryExtensions;

/// Intermediate merge state for one participating region while collecting
/// terminal correctness watermarks across merge-scan sub-stages.
enum MergeState {
    /// At least one branch reported that this region cannot prove a safe
    /// checkpoint watermark for the current query round.
    Unproved,
    /// All seen branches agree the region can advance safely to this sequence.
    Proved(u64),
    /// Different proved sequences were reported for the same region. The final
    /// result is degraded to `None`, and the collected values are logged.
    Conflict {
        /// Distinct proved watermark candidates reported for the region.
        watermarks: Vec<u64>,
    },
}

lazy_static! {
    /// Timer of different stages in query.
    pub static ref QUERY_STAGE_ELAPSED: HistogramVec = register_histogram_vec!(
        "greptime_query_stage_elapsed",
        "query engine time elapsed during each stage",
        &["stage"],
        vec![0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0, 60.0, 300.0]
    )
    .unwrap();
    pub static ref PARSE_SQL_ELAPSED: Histogram = QUERY_STAGE_ELAPSED
        .with_label_values(&["parse_sql"]);
    pub static ref PARSE_PROMQL_ELAPSED: Histogram = QUERY_STAGE_ELAPSED
        .with_label_values(&["parse_promql"]);
    pub static ref OPTIMIZE_LOGICAL_ELAPSED: Histogram = QUERY_STAGE_ELAPSED
        .with_label_values(&["optimize_logicalplan"]);
    pub static ref OPTIMIZE_PHYSICAL_ELAPSED: Histogram = QUERY_STAGE_ELAPSED
        .with_label_values(&["optimize_physicalplan"]);
    pub static ref CREATE_PHYSICAL_ELAPSED: Histogram = QUERY_STAGE_ELAPSED
        .with_label_values(&["create_physicalplan"]);
    pub static ref EXEC_PLAN_ELAPSED: Histogram = QUERY_STAGE_ELAPSED
        .with_label_values(&["execute_plan"]);
    pub static ref MERGE_SCAN_POLL_ELAPSED: Histogram = QUERY_STAGE_ELAPSED
        .with_label_values(&["merge_scan_poll"]);

    pub static ref MERGE_SCAN_REGIONS: Histogram = register_histogram!(
        "greptime_query_merge_scan_regions",
        "query merge scan regions"
    )
    .unwrap();
    pub static ref MERGE_SCAN_ERRORS_TOTAL: IntCounter = register_int_counter!(
        "greptime_query_merge_scan_errors_total",
        "query merge scan errors total"
    )
    .unwrap();
    pub static ref PUSH_DOWN_FALLBACK_ERRORS_TOTAL: IntCounter = register_int_counter!(
        "greptime_push_down_fallback_errors_total",
        "query push down fallback errors total"
    )
    .unwrap();

    pub static ref QUERY_MEMORY_POOL_USAGE_BYTES: IntGauge = register_int_gauge!(
        "greptime_query_memory_pool_usage_bytes",
        "current query memory pool usage in bytes"
    )
    .unwrap();

    pub static ref QUERY_MEMORY_POOL_REJECTED_TOTAL: IntCounter = register_int_counter!(
        "greptime_query_memory_pool_rejected_total",
        "total number of query memory allocations rejected"
    )
    .unwrap();

    /// Remote dynamic filter fanout RPC results, labeled with status.
    pub static ref REMOTE_DYN_FILTER_UPDATE_RPC_TOTAL: IntCounterVec = register_int_counter_vec!(
        "greptime_query_remote_dyn_filter_update_rpc_total",
        "remote dynamic filter fanout RPC results",
        &["status"]
    )
    .unwrap();

    /// Remote dynamic filter fanout payload bytes.
    pub static ref REMOTE_DYN_FILTER_PAYLOAD_BYTES: Histogram = register_histogram!(
        "greptime_query_remote_dyn_filter_payload_bytes",
        "remote dynamic filter fanout payload bytes",
        vec![
            128.0, 256.0, 512.0, 1024.0, 2048.0, 4096.0, 8192.0, 16384.0, 32768.0,
            65536.0, 131072.0, 262144.0, 524288.0,
        ]
    )
    .unwrap();

    /// Remote dynamic filter encode results, labeled with result.
    pub static ref REMOTE_DYN_FILTER_ENCODE_TOTAL: IntCounterVec = register_int_counter_vec!(
        "greptime_query_remote_dyn_filter_encode_total",
        "remote dynamic filter encode results",
        &["result"]
    )
    .unwrap();

    /// Statements the native PromQL route refused, by the cause it recorded.
    ///
    /// A refused statement fails: no other route plans it, so the counter and the log line beside
    /// it are what make its rate observable per cause.
    pub static ref NATIVE_PROMQL_DECLINED_TOTAL: IntCounterVec = register_int_counter_vec!(
        "greptime_query_native_promql_declined_total",
        "native PromQL expressions the route refused, by cause",
        &["reason"]
    )
    .unwrap();

    /// Statements whose metadata drop the native PromQL planner could not prove for its key
    /// columns, by reason.
    ///
    /// A plan-time risk hint, not a record of work done. The canonical pass decides a drop from the
    /// labels a tree reports; the one fact those labels cannot state is the scan's key columns: a
    /// primary-key column that holds `NULL` in one series and `''` in another decodes to an absent
    /// and to an empty label, and a name-dropping kernel drops the empty one with the metadata
    /// labels, so two such series can leave it as one label set. Nothing is collected for that pair,
    /// so this counts the statements where it is possible at all.
    ///
    /// The statement is counted when *every* input's key columns lack the proof - the fact is taken
    /// as an `all` over the inputs, like the flag that reports it. Being counted therefore does not
    /// mean a collision happens: the pair needs two stored series that agree on every other label,
    /// and it says nothing about whether anything was collected above them.
    pub static ref DUPLICATE_LABELSET_CHECK_UNPROVED_TOTAL: IntCounterVec =
        register_int_counter_vec!(
            "greptime_query_duplicate_labelset_check_unproved_total",
            "native PromQL statements whose metadata drop its key columns could not prove, by reason",
            &["reason"]
        )
        .unwrap();
}

/// A stream to call the callback once a RecordBatch stream is done.
pub struct OnDone<F> {
    stream: SendableRecordBatchStream,
    callback: Option<F>,
}

impl<F> OnDone<F> {
    /// Attaches a `callback` to invoke once the `stream` is terminated.
    pub fn new(stream: SendableRecordBatchStream, callback: F) -> Self {
        Self {
            stream,
            callback: Some(callback),
        }
    }
}

impl<F: FnOnce() + Unpin> RecordBatchStream for OnDone<F> {
    fn name(&self) -> &str {
        self.stream.name()
    }

    fn schema(&self) -> SchemaRef {
        self.stream.schema()
    }

    fn output_ordering(&self) -> Option<&[OrderOption]> {
        self.stream.output_ordering()
    }

    fn metrics(&self) -> Option<RecordBatchMetrics> {
        self.stream.metrics()
    }
}

impl<F: FnOnce() + Unpin> Stream for OnDone<F> {
    type Item = common_recordbatch::error::Result<RecordBatch>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        match ready!(Pin::new(&mut self.stream).poll_next(cx)) {
            Some(rb) => Poll::Ready(Some(rb)),
            None => {
                if let Some(callback) = self.callback.take() {
                    callback();
                }
                Poll::Ready(None)
            }
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.stream.size_hint()
    }
}

pub struct RegionWatermarkMetricsStream {
    stream: SendableRecordBatchStream,
    plan: Arc<dyn ExecutionPlan>,
}

impl RegionWatermarkMetricsStream {
    pub fn new(stream: SendableRecordBatchStream, plan: Arc<dyn ExecutionPlan>) -> Self {
        Self { stream, plan }
    }
}

impl RecordBatchStream for RegionWatermarkMetricsStream {
    fn name(&self) -> &str {
        self.stream.name()
    }

    fn schema(&self) -> SchemaRef {
        self.stream.schema()
    }

    fn output_ordering(&self) -> Option<&[OrderOption]> {
        self.stream.output_ordering()
    }

    fn metrics(&self) -> Option<RecordBatchMetrics> {
        let mut metrics = self.stream.metrics()?;
        let report = collect_plan_scan_report(self.plan.clone());
        if !report.piece_watermarks.is_empty() {
            metrics.piece_watermarks = report.piece_watermarks;
        }
        if !report.piece_relations.is_empty() {
            metrics.piece_relations = report.piece_relations;
        }
        if let Some(scanned_regions) = report.scanned_regions {
            metrics.scanned_regions = Some(scanned_regions);
        }
        Some(metrics)
    }
}

impl Stream for RegionWatermarkMetricsStream {
    type Item = common_recordbatch::error::Result<RecordBatch>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        Pin::new(&mut self.stream).poll_next(cx)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.stream.size_hint()
    }
}

/// Returns whether terminal region watermark metrics should be collected for the query context.
pub fn should_collect_region_watermark_from_query_ctx(query_ctx: &QueryContextRef) -> Result<bool> {
    Ok(
        FlowQueryExtensions::parse_flow_extensions(&query_ctx.extensions())?
            .is_some_and(|extensions| extensions.should_collect_region_watermark()),
    )
}

/// Attaches terminal region watermark metrics to `stream` when collection is requested.
pub fn maybe_attach_region_watermark_metrics(
    stream: SendableRecordBatchStream,
    plan: Arc<dyn ExecutionPlan>,
    should_collect_region_watermark: bool,
) -> SendableRecordBatchStream {
    if should_collect_region_watermark {
        Box::pin(RegionWatermarkMetricsStream::new(stream, plan))
    } else {
        stream
    }
}

pub fn terminal_recordbatch_metrics_from_plan(
    plan: Arc<dyn ExecutionPlan>,
) -> Option<RecordBatchMetrics> {
    let report = collect_plan_scan_report(plan);
    if report.piece_watermarks.is_empty() && report.piece_relations.is_empty() {
        None
    } else {
        Some(RecordBatchMetrics {
            piece_watermarks: report.piece_watermarks,
            piece_relations: report.piece_relations,
            scanned_regions: report.scanned_regions,
            ..Default::default()
        })
    }
}

/// Collects terminal record-batch metrics from `plan` only when requested.
pub fn terminal_recordbatch_metrics_from_plan_if_requested(
    plan: Option<Arc<dyn ExecutionPlan>>,
    should_collect_region_watermark: bool,
) -> Option<RecordBatchMetrics> {
    if should_collect_region_watermark {
        plan.and_then(terminal_recordbatch_metrics_from_plan)
    } else {
        None
    }
}

/// The key of one piece: the region that ran the scan, the region that allocated the delivered
/// rows' sequences, and the creator-side expression those rows belong to.
type PieceKey = (u64, u64, Option<String>);

/// What a plan proves about the regions it read, independently of what those regions reported.
struct PlanScanReport {
    /// What each region scan delivered, piece by piece, across the plan's merge scans.
    piece_watermarks: Vec<PieceWatermark>,
    /// Which creator's domains each region scan found it holds, stated by a scan that refused to
    /// read because the pieces it was dispatched for are not the data it has.
    piece_relations: Vec<PieceRelation>,
    /// The regions the plan asked for a scan of, or `None` when the plan holds no merge scan to
    /// state them with.
    scanned_regions: Option<Vec<u64>>,
}

/// Collects the plan's own statement of the regions it read together with what they delivered.
///
/// The two are one walk because they are two views of one plan: `piece_watermarks` comes from what
/// the branches reported, `scanned_regions` from the regions the merge scans were built over. The
/// second does not shrink when a branch reports nothing, which is what lets a consumer of the
/// first see a region that went unstated instead of reading the report as complete.
fn collect_plan_scan_report(plan: Arc<dyn ExecutionPlan>) -> PlanScanReport {
    let mut merged = BTreeMap::<PieceKey, BTreeSet<u64>>::new();
    let mut relations = BTreeSet::<PieceRelation>::new();
    let mut scanned_regions = BTreeSet::<u64>::new();
    let mut states_plan = false;
    let mut stack = vec![plan];

    while let Some(plan) = stack.pop() {
        if let Some(merge_scan) = plan.downcast_ref::<MergeScanExec>()
            && !merge_scan.is_flow_sink_scan()
        {
            states_plan = true;
            scanned_regions.extend(merge_scan.regions().iter().map(|region| region.as_u64()));
            let states = merge_scan.sub_stage_metrics();
            merge_merge_scan_piece_watermarks(&mut merged, states.clone());
            merge_merge_scan_piece_relations(&mut relations, states);
        }
        stack.extend(plan.children().into_iter().cloned());
    }

    PlanScanReport {
        piece_watermarks: finalize_piece_watermarks(merged),
        piece_relations: relations.into_iter().collect(),
        scanned_regions: states_plan.then(|| scanned_regions.into_iter().collect()),
    }
}

/// Merges a batch of piece watermarks into the merged state, keeping every stated boundary.
///
/// Two reports of one `(scanned_region, creator, partition_expr)` are two statements about the
/// same rows, and nothing in them says which of the two this plan covered: the greater would
/// claim delivery of a range one branch never read, and the lesser would shrink the range the
/// other branch did read. Both are therefore kept as stated, so a consumer that needs one
/// boundary for a piece sees the disagreement and refuses it instead of folding it away here.
fn merge_piece_watermarks(
    merged: &mut BTreeMap<PieceKey, BTreeSet<u64>>,
    pieces: impl IntoIterator<Item = PieceWatermark>,
) {
    for entry in entries {
        merged
            .entry((scanned_region, creator, partition_expr))
            .or_default()
            .insert(seq_h);
    }
}

/// Merges what the branches of one merge scan reported.
///
/// A region the merge scan read whose branches reported no piece of it states nothing: it either
/// delivered nothing *and* proved so, or it never reported through this protocol at all (an older
/// datanode in a rolling upgrade sends region-keyed watermarks, which decode to no piece). A
/// number invented for it — 0 or otherwise — would be accepted as delivery proven up to that
/// number, so the region is left unstated and the consumer sees a region it cannot place instead
/// of a bound it never proved. [`PlanScanReport::scanned_regions`] is what names that region for
/// the consumer: the plan still lists it, so "unstated" is visible rather than self-consistent.
fn merge_merge_scan_piece_watermarks(
    merged: &mut BTreeMap<PieceKey, BTreeSet<u64>>,
    sub_stage_metrics: impl IntoIterator<Item = RecordBatchMetrics>,
) {
    let regions = regions.into_iter().collect::<Vec<_>>();
    let mut proved_or_unproved_regions = BTreeSet::new();
    for metrics in sub_stage_metrics {
        proved_or_unproved_regions.extend(
            metrics
                .region_watermarks
                .iter()
                .map(|entry| entry.region_id),
        );
        merge_region_watermark_entries(merged, metrics.region_watermarks);
    }

    // Regions listed by a MergeScanExec participated even when no sub-stage can
    // prove a watermark. Merge missing per-scan region entries as explicit
    // `None` entries so an unproved participating branch vetoes any proof from
    // another branch for the same region.
    merge_region_watermark_entries(
        merged,
        regions
            .into_iter()
            .filter(|region_id| !proved_or_unproved_regions.contains(region_id))
            .map(|region_id| RegionWatermarkEntry {
                region_id,
                watermark: None,
            }),
    );
}

/// Merges the holder→creator relations the branches of one merge scan reported.
///
/// A relation states which creator's domain a holder found it holds and no boundary at all, so
/// two reports of one relation are one relation: the set is what the round states about the
/// distribution of the data, not a sequence of deliveries it made.
fn merge_merge_scan_piece_relations(
    relations: &mut BTreeSet<PieceRelation>,
    sub_stage_metrics: impl IntoIterator<Item = RecordBatchMetrics>,
) {
    for metrics in sub_stage_metrics {
        relations.extend(metrics.piece_relations);
    }
}

fn finalize_piece_watermarks(merged: BTreeMap<PieceKey, BTreeSet<u64>>) -> Vec<PieceWatermark> {
    let mut report = Vec::with_capacity(merged.len());
    for ((scanned_region, creator, partition_expr), boundaries) in merged {
        for seq_h in boundaries {
            report.push(PieceWatermark {
                scanned_region,
                creator,
                partition_expr: partition_expr.clone(),
                seq_h,
            });
        }
    }
    report
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use api::v1::region::{RemoteDynFilterUnregister, RemoteDynFilterUpdate};
    use async_trait::async_trait;
    use datafusion::arrow::datatypes::Schema as ArrowSchema;
    use datafusion::execution::SessionStateBuilder;
    use datafusion::physical_plan::empty::EmptyExec;
    use datafusion_expr::LogicalPlanBuilder;
    use session::ReadPreference;
    use session::context::QueryContextBuilder;
    use store_api::storage::RegionId;
    use table::table_name::TableName;

    use super::*;
    use crate::dist_plan::RemoteDynFilterProducerId;
    use crate::options::{FLOW_RETURN_REGION_SEQ, FLOW_SINK_TABLE_ID};
    use crate::region_query::RegionQueryHandler;

    struct NoopRegionQueryHandler;

    #[async_trait]
    impl RegionQueryHandler for NoopRegionQueryHandler {
        async fn select_target(
            &self,
            _read_preference: ReadPreference,
            _region_id: RegionId,
        ) -> Result<crate::region_query::RegionQueryTarget> {
            unreachable!("metrics tests should not execute remote queries")
        }

        async fn do_get(
            &self,
            _target: &crate::region_query::RegionQueryTarget,
            _request: common_query::request::QueryRequest,
        ) -> Result<SendableRecordBatchStream> {
            unreachable!("metrics tests should not execute remote queries")
        }

        async fn handle_remote_dyn_filter_update(
            &self,
            _target: &crate::region_query::RegionQueryTarget,
            _query_id: String,
            _update: RemoteDynFilterUpdate,
        ) -> Result<()> {
            unreachable!("metrics tests should not send remote dyn filter updates")
        }

        async fn handle_remote_dyn_filter_unregister(
            &self,
            _target: &crate::region_query::RegionQueryTarget,
            _query_id: String,
            _unregister: RemoteDynFilterUnregister,
        ) -> Result<()> {
            unreachable!("metrics tests should not send remote dyn filter unregisters")
        }
    }

    fn metrics_with_region_watermarks(entries: &[(u64, Option<u64>)]) -> RecordBatchMetrics {
        RecordBatchMetrics {
            region_watermarks: entries
                .iter()
                .map(|(region_id, watermark)| RegionWatermarkEntry {
                    region_id: *region_id,
                    watermark: *watermark,
                })
                .collect(),
            ..Default::default()
        }
    }

    fn test_merge_scan_exec(table_id: u32, query_ctx: QueryContextRef) -> Arc<dyn ExecutionPlan> {
        let session_state = SessionStateBuilder::new().with_default_features().build();
        let plan = LogicalPlanBuilder::empty(false).build().unwrap();
        let schema = ArrowSchema::empty();

        Arc::new(
            MergeScanExec::new(
                &session_state,
                TableName::new("greptime", "public", "test"),
                vec![RegionId::new(table_id, 0)],
                plan,
                &schema,
                Arc::new(NoopRegionQueryHandler),
                query_ctx,
                1,
                Some(RemoteDynFilterProducerId::new(0)),
                false,
            )
            .unwrap(),
        )
    }

    fn flow_query_ctx_with_sink_table_id(sink_table_id: u32) -> QueryContextRef {
        Arc::new(
            QueryContextBuilder::default()
                .set_extension(FLOW_RETURN_REGION_SEQ.to_string(), "true".to_string())
                .set_extension(FLOW_SINK_TABLE_ID.to_string(), sink_table_id.to_string())
                .build(),
        )
    }

    #[test]
    fn terminal_metrics_returns_none_without_merge_scan() {
        let plan: Arc<dyn ExecutionPlan> = Arc::new(EmptyExec::new(Arc::new(ArrowSchema::empty())));
        assert!(terminal_recordbatch_metrics_from_plan(plan).is_none());
    }

    #[test]
    fn terminal_metrics_skip_flow_sink_merge_scan_regions() {
        let query_ctx = flow_query_ctx_with_sink_table_id(42);
        let plan = test_merge_scan_exec(42, query_ctx);

        assert!(terminal_recordbatch_metrics_from_plan(plan).is_none());
    }

    #[test]
    fn terminal_metrics_keep_source_merge_scan_regions_with_sink_extension() {
        let query_ctx = flow_query_ctx_with_sink_table_id(42);
        let plan = test_merge_scan_exec(43, query_ctx);

        assert_eq!(
            terminal_recordbatch_metrics_from_plan(plan)
                .unwrap()
                .region_watermarks,
            vec![RegionWatermarkEntry {
                region_id: RegionId::new(43, 0).as_u64(),
                watermark: None,
            }]
        );
    }

    /// Two branches of one holder state that holder's numbering read to 7 and to 9, which is two
    /// statements about the same rows: the report keeps both, so a consumer that needs one bound
    /// for the piece sees the disagreement and refuses the round instead of skipping rows only one
    /// branch read.
    #[test]
    fn merge_merge_scan_piece_watermarks_keeps_a_divergent_own_bound() {
        let branch = |seq_h: u64| {
            let report = Arc::new(PieceWatermarkAccumulator::new(9));
            report.state(9, None, seq_h);
            RecordBatchMetrics {
                piece_watermarks: report.report(),
                ..Default::default()
            }
        };

        for reports in [[7, 9], [9, 7]] {
            let mut merged = BTreeMap::new();

            merge_merge_scan_piece_watermarks(&mut merged, reports.map(branch));

            assert_eq!(
                finalize_piece_watermarks(merged),
                vec![own_piece(9, 7), own_piece(9, 9)],
                "two boundaries of one piece are kept as stated, in either order"
            );
        }
    }

    /// Two reports of one foreign piece state delivery of `(C, 7]` and `(C, 9]` of the creator's
    /// numbering. Nothing in them says which of the two the plan covered, so the report keeps both
    /// rather than claiming the union: a consumer refusing one piece with two boundaries can retry,
    /// a consumer handed the greater one would skip the rows only the lesser read.
    #[test]
    fn merge_merge_scan_piece_watermarks_keeps_a_divergent_foreign_delivery() {
        for reports in [[7, 9], [9, 7]] {
            let mut merged = BTreeMap::new();

            merge_merge_scan_piece_watermarks(
                &mut merged,
                reports.map(|seq_h| RecordBatchMetrics {
                    piece_watermarks: vec![PieceWatermark {
                        scanned_region: 3,
                        creator: 1,
                        partition_expr: None,
                        seq_h,
                    }],
                    ..Default::default()
                }),
            );

            let divergent = |seq_h: u64| PieceWatermark {
                scanned_region: 3,
                creator: 1,
                partition_expr: None,
                seq_h,
            };
            assert_eq!(
                finalize_piece_watermarks(merged),
                vec![divergent(7), divergent(9)],
                "two reports of one foreign piece are kept as stated, in either order"
            );
        }
    }

    /// A foreign delivery never stands in for the holder's own bound: an own bound a branch left
    /// unproved stays unproved, however far the other creator got.
    #[test]
    fn merge_merge_scan_piece_watermarks_keeps_an_unproved_own_bound_unproved() {
        let mut merged = BTreeMap::new();

        merge_merge_scan_region_watermarks(&mut merged, [1, 2], std::iter::empty());

        assert_eq!(
            finalize_region_watermarks(merged),
            vec![
                RegionWatermarkEntry {
                    region_id: 1,
                    watermark: None,
                },
                RegionWatermarkEntry {
                    region_id: 2,
                    watermark: None,
                },
            ]
        );
    }

    #[test]
    fn merge_merge_scan_region_watermarks_keeps_matching_proved_values() {
        let mut merged = BTreeMap::new();

        merge_merge_scan_region_watermarks(
            &mut merged,
            [42],
            [
                metrics_with_region_watermarks(&[(42, Some(7))]),
                metrics_with_region_watermarks(&[(42, Some(7))]),
            ],
        );

        assert_eq!(
            finalize_region_watermarks(merged),
            vec![RegionWatermarkEntry {
                region_id: 42,
                watermark: Some(7),
            }]
        );
    }

    #[test]
    fn merge_merge_scan_region_watermarks_degrades_conflicting_proved_values() {
        let mut merged = BTreeMap::new();

        merge_merge_scan_region_watermarks(
            &mut merged,
            [7],
            [
                metrics_with_region_watermarks(&[(7, Some(11))]),
                metrics_with_region_watermarks(&[(7, Some(13))]),
            ],
        );

        assert_eq!(
            finalize_region_watermarks(merged),
            vec![RegionWatermarkEntry {
                region_id: 7,
                watermark: None,
            }]
        );
    }

    #[test]
    fn merge_merge_scan_region_watermarks_none_vetoes_proved_value() {
        let mut merged = BTreeMap::new();

        merge_merge_scan_region_watermarks(
            &mut merged,
            [9],
            [
                metrics_with_region_watermarks(&[(9, Some(21))]),
                metrics_with_region_watermarks(&[(9, None)]),
            ],
        );

        assert_eq!(
            finalize_region_watermarks(merged),
            vec![RegionWatermarkEntry {
                region_id: 9,
                watermark: None,
            }]
        );
    }

    #[test]
    fn merge_merge_scan_region_watermarks_none_vetoes_proved_value_regardless_of_order() {
        let mut merged = BTreeMap::new();

        merge_merge_scan_region_watermarks(
            &mut merged,
            [9],
            [
                metrics_with_region_watermarks(&[(9, None)]),
                metrics_with_region_watermarks(&[(9, Some(21))]),
            ],
        );

        assert_eq!(
            finalize_region_watermarks(merged),
            vec![RegionWatermarkEntry {
                region_id: 9,
                watermark: None,
            }]
        );
    }

    #[test]
    fn merge_merge_scan_region_watermarks_missing_branch_vetoes_proved_value() {
        let mut merged = BTreeMap::new();

        merge_merge_scan_region_watermarks(
            &mut merged,
            [9],
            [metrics_with_region_watermarks(&[(9, Some(21))])],
        );
        merge_merge_scan_region_watermarks(&mut merged, [9], std::iter::empty());

        assert_eq!(
            finalize_region_watermarks(merged),
            vec![RegionWatermarkEntry {
                region_id: 9,
                watermark: None,
            }]
        );
    }

    #[test]
    fn merge_merge_scan_region_watermarks_missing_branch_vetoes_proved_value_regardless_of_order() {
        let mut merged = BTreeMap::new();

        merge_merge_scan_region_watermarks(&mut merged, [9], std::iter::empty());
        merge_merge_scan_region_watermarks(
            &mut merged,
            [9],
            [metrics_with_region_watermarks(&[(9, Some(21))])],
        );

        assert_eq!(
            finalize_region_watermarks(merged),
            vec![RegionWatermarkEntry {
                region_id: 9,
                watermark: None,
            }]
        );
    }
}
