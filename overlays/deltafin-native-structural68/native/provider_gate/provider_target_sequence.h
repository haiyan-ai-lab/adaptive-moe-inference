#ifndef DELTAFIN_PROVIDER_TARGET_SEQUENCE_H
#define DELTAFIN_PROVIDER_TARGET_SEQUENCE_H

#include "provider_target_tape.h"

#include <ATen/ATen.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace deltafin::provider_internal {

constexpr std::size_t kTargetSequenceMaxPositions = 64;
constexpr std::array<std::uint32_t, 5> kDSparkTargetCaptureLayers{
    2, 23, 47, 71, 89};
constexpr std::array<std::uint32_t, 8> kExactK3ResidualAnchorLayers{
    0, 12, 24, 36, 48, 60, 72, 84};

/*
 * Execution profiles always carry checkpoint-physical layer IDs.  A profile
 * may skip layers, but it must never renumber the surviving cache, spine,
 * router, telemetry, or DSpark-tap identities.
 */
enum class TargetSequenceProfile : std::uint32_t {
  Full93 = 1,
  Structural68 = 2,
};

constexpr std::array<std::uint32_t, 68> kStructural68PhysicalLayers{
    0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 17, 18, 19, 20,
    21, 22, 23, 24, 33, 34, 35, 36, 44, 45, 46, 47, 48, 53, 54, 55, 56,
    57, 58, 59, 60, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 74, 75,
    76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92};

[[nodiscard]] constexpr bool target_sequence_profile_contains(
    const TargetSequenceProfile profile, const std::uint32_t physical_layer) {
  if (physical_layer >= kTargetLayerCount) {
    return false;
  }
  if (profile == TargetSequenceProfile::Full93) {
    return true;
  }
  if (profile != TargetSequenceProfile::Structural68) {
    return false;
  }
  for (const std::uint32_t active : kStructural68PhysicalLayers) {
    if (active == physical_layer) {
      return true;
    }
  }
  return false;
}

[[nodiscard]] constexpr std::uint32_t target_sequence_profile_successor(
    const TargetSequenceProfile profile, const std::uint32_t physical_layer) {
  if (profile == TargetSequenceProfile::Full93) {
    return physical_layer < kTargetLayerCount - 1 ? physical_layer + 1
                                                  : kTargetLayerCount;
  }
  if (profile == TargetSequenceProfile::Structural68) {
    for (const std::uint32_t active : kStructural68PhysicalLayers) {
      if (active > physical_layer) {
        return active;
      }
    }
  }
  return kTargetLayerCount;
}

[[nodiscard]] constexpr std::size_t target_sequence_profile_layer_count(
    const TargetSequenceProfile profile) {
  return profile == TargetSequenceProfile::Full93
             ? kTargetLayerCount
             : profile == TargetSequenceProfile::Structural68
                   ? kStructural68PhysicalLayers.size()
                   : 0;
}

[[nodiscard]] constexpr std::size_t target_sequence_profile_mla_count(
    const TargetSequenceProfile profile) {
  std::size_t count = 0;
  for (std::uint32_t layer = 0; layer < kTargetLayerCount; ++layer) {
    if (target_sequence_profile_contains(profile, layer) &&
        target_layer_uses_mla(layer)) {
      ++count;
    }
  }
  return count;
}

[[nodiscard]] constexpr std::size_t target_sequence_profile_kda_count(
    const TargetSequenceProfile profile) {
  return target_sequence_profile_layer_count(profile) -
         target_sequence_profile_mla_count(profile);
}

[[nodiscard]] constexpr bool
target_sequence_profile_preserves_exact_residual_schedule(
    const TargetSequenceProfile profile) {
  for (const std::uint32_t physical : kExactK3ResidualAnchorLayers) {
    if (!target_sequence_profile_contains(profile, physical)) {
      return false;
    }
  }
  return true;
}

/* Reset discards positions, not execution identity. A subsequent request must
 * rebuild the same profile's zero-position cache bank rather than silently
 * allocating Full93 and switching back at the next begin. */
[[nodiscard]] constexpr TargetSequenceProfile target_sequence_reset_profile(
    const TargetSequenceProfile profile) {
  return profile;
}

/* Native regression hook implemented beside the production session registry.
 * It composes the public reset ABI with the same profile-staging helper used
 * by target-sequence begin. The synthetic tape test separately covers a real
 * Structural68 execute/commit; together they pin commit -> reset -> next
 * Structural68 request without binding the multi-gigabyte K3 globals. */
void test_structural68_target_state_reset_runtime_contract();

static_assert(target_sequence_profile_kda_count(
                  TargetSequenceProfile::Structural68) == 50);
static_assert(target_sequence_profile_mla_count(
                  TargetSequenceProfile::Structural68) == 18);
static_assert(target_sequence_profile_preserves_exact_residual_schedule(
    TargetSequenceProfile::Full93));
static_assert(target_sequence_profile_preserves_exact_residual_schedule(
    TargetSequenceProfile::Structural68));
static_assert(kStructural68PhysicalLayers[2] == kDSparkTargetCaptureLayers[0]);
static_assert(kStructural68PhysicalLayers[19] == kDSparkTargetCaptureLayers[1]);
static_assert(kStructural68PhysicalLayers[28] == kDSparkTargetCaptureLayers[2]);
static_assert(kStructural68PhysicalLayers[47] == kDSparkTargetCaptureLayers[3]);
static_assert(kStructural68PhysicalLayers[64] == kDSparkTargetCaptureLayers[4]);

enum class TargetSequenceMode : std::uint32_t {
  /* Ordinary prompt ingestion: only the complete chunk may be committed. */
  Prefill = 1,
  /* Wide target verification: any completed row prefix may be committed. */
  Verify = 2,
};

enum class TargetSequenceState : std::uint32_t {
  Active = 1,
  WaitingForExperts = 2,
  ReadyForTail = 3,
  ReadyToCommit = 4,
  Committed = 5,
  Cancelled = 6,
  Poisoned = 7,
};

/*
 * Fixed provider-owned route mailbox.  Rust eventually needs only the IDs and
 * raw fp32 weight bits; the routed activation remains an ATen tensor owned by
 * the linked provider.  A row is intentionally one bounded expert tile: only
 * its canonical 16-expert set has to be resident while it executes, never the
 * potentially hundreds-of-experts union across a 64-position prompt chunk.
 */
struct TargetSequenceRouteRow {
  std::uint16_t row_index = 0;
  MoeRouteT1 route;
  at::Tensor routed_input;
};

struct TargetSequenceExpertMailbox {
  std::uint32_t layer_index = 0;
  std::uint64_t spine_generation = 0;
  std::uint16_t row_count = 0;
  std::array<TargetSequenceRouteRow, kTargetSequenceMaxPositions> rows{};
};

/* Scheduling-only disk-read hint. IDs are canonical ascending and never
 * replace, reorder, or weight the authoritative mailbox route. */
struct TargetSequencePrefetchHint {
  std::uint32_t source_layer = 0;
  std::uint32_t target_layer = 0;
  std::uint16_t expert_count = 0;
  std::array<std::uint16_t, kPilotMaxPrefetch> expert_ids{};
};

enum class TargetSequenceLayerPrepareKind : std::uint32_t {
  DenseCompleted = 1,
  ExpertRowsRequired = 2,
};

struct TargetSequenceStats {
  std::uint64_t positions = 0;
  std::uint64_t streamed_layer_passes = 0;
  std::uint64_t attention_rows = 0;
  std::uint64_t expert_row_requests = 0;
  std::uint64_t expert_rows_completed = 0;
  std::uint64_t expert_tiles_completed = 0;
  std::uint64_t tail_rows = 0;
  std::uint64_t tail_provider_dispatches = 0;
  std::uint64_t maximum_live_streamed_layers = 0;
  std::uint64_t maximum_experts_per_request = 0;
  std::uint64_t maximum_positions_per_expert_tile = 0;
  std::uint64_t staged_kda_storage_bytes = 0;
  std::uint64_t verify_snapshot_bytes = 0;
  std::uint64_t projected_mla_storage_bytes = 0;
  std::uint64_t additional_mla_storage_bytes = 0;
  /* Internal qualification counters; the stable public ABI ignores these. */
  std::uint64_t dense_mlp_provider_dispatches = 0;
  std::uint64_t dense_mlp_rows = 0;
  std::uint64_t kda_input_provider_dispatches = 0;
  std::uint64_t kda_input_equivalent_rowwise_dispatches = 0;
  std::uint64_t kda_dependent_provider_dispatches = 0;
  std::uint64_t kda_dependent_equivalent_rowwise_dispatches = 0;
  std::uint64_t kda_shortconv_provider_dispatches = 0;
  std::uint64_t kda_recurrent_rows = 0;
  std::uint64_t kda_output_provider_dispatches = 0;
  std::uint64_t kda_output_rows = 0;
  std::uint64_t mla_position_provider_dispatches = 0;
  std::uint64_t mla_position_rows = 0;
  std::uint64_t moe_prepare_provider_dispatches = 0;
  std::uint64_t moe_prepare_rows = 0;
  std::uint64_t moe_router_dispatches = 0;
  std::uint64_t moe_routed_down_dispatches = 0;
  std::uint64_t moe_shared_dispatches = 0;
  std::uint64_t moe_route_materializations = 0;
  std::uint64_t moe_route_host_transfers = 0;
  std::uint64_t moe_routed_input_host_transfers = 0;
  std::uint64_t moe_complete_provider_dispatches = 0;
  std::uint64_t moe_complete_rows = 0;
  std::uint64_t moe_routed_up_dispatches = 0;
  std::uint64_t pilot_prediction_dispatches = 0;
  std::uint64_t pilot_prediction_rows = 0;
  std::uint64_t pilot_hint_issues = 0;
  std::uint64_t pilot_hint_experts = 0;
  std::uint64_t pilot_max_union_candidates = 0;
  std::uint64_t pilot_score_materializations = 0;
  std::uint64_t pilot_score_elisions = 0;
};

/*
 * A compiled, layer-major transaction over 1..64 target positions.  The
 * caller supplies one resident/transient layer at a time; prepare_layer uses
 * it for every row before the caller advances the spine stream.  No pointer to
 * a KDA/MLA/residual layer binding survives that call.  Routed layers retain a
 * tensor-handle copy of only their one MoeSpineT1 until all row expert tiles
 * complete.
 *
 * Persistent caches are never mutated during compute.  Prefill publishes all
 * rows only after every layer and tail succeeds.  Verify retains KDA row
 * boundaries and MLA's contiguous candidate rows, allowing an accepted prefix
 * to publish without replaying target math.  The memory cost of those KDA
 * boundaries is reported exactly in stats().verify_snapshot_bytes.  The
 * optional full-commit-only Verify contract instead retains exactly one final
 * KDA state per layer and rejects every partial publication.
 */
class TargetSequenceTape {
 public:
  TargetSequenceTape(const TargetPositionBindings& bindings,
                     at::Tensor input_hidden_rows, TargetSequenceMode mode,
                     bool capture_dspark_rows = false,
                     bool full_commit_only = false,
                     TargetSequenceProfile profile =
                         TargetSequenceProfile::Full93);
  ~TargetSequenceTape();

  TargetSequenceTape(const TargetSequenceTape&) = delete;
  TargetSequenceTape& operator=(const TargetSequenceTape&) = delete;
  TargetSequenceTape(TargetSequenceTape&&) = delete;
  TargetSequenceTape& operator=(TargetSequenceTape&&) = delete;

  [[nodiscard]] TargetSequenceLayerPrepareKind
  prepare_layer(const TargetLayerBinding& layer);

  [[nodiscard]] TargetSequenceExpertMailbox expert_mailbox() const;
  [[nodiscard]] TargetSequencePrefetchHint take_prefetch_hint() noexcept;
  void finish_expert_row(std::uint16_t row_index,
                         std::uint64_t spine_generation,
                         const CanonicalExpertBatchT1& experts,
                         const MoeRunOptions& options);
  void finish_expert_tile(
      std::uint16_t first_row, std::uint16_t row_count,
      std::uint64_t spine_generation,
      const CanonicalExpertPositionTileT1& experts,
      const MoeRunOptions& options);

  [[nodiscard]] std::span<const std::uint32_t> finish_tail();
  [[nodiscard]] at::Tensor dspark_target_rows() const;
  void commit_all();
  void commit_prefix(std::size_t positions);
  void cancel();

  [[nodiscard]] TargetSequenceState state() const;
  [[nodiscard]] TargetSequenceMode mode() const noexcept;
  [[nodiscard]] std::size_t position_count() const noexcept;
  [[nodiscard]] std::uint32_t next_layer_index() const;
  [[nodiscard]] std::uint32_t successor_layer_index(
      std::uint32_t physical_layer) const;
  [[nodiscard]] TargetSequenceProfile profile() const noexcept;
  [[nodiscard]] TargetSequenceStats stats() const;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace deltafin::provider_internal

#endif
