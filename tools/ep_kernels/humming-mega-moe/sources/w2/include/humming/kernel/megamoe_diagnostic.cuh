#pragma once

#ifndef MEGAMOE_COMPUTE_DIAGNOSTIC
#define MEGAMOE_COMPUTE_DIAGNOSTIC 0
#endif

// Diagnostic-only ABI. All fields are u64; one record per physical grid CTA.
// Only compute CTAs write, once at Exit. Graph owns the fixed output allocation.
struct alignas(16) MegaMoEDiagnosticRecord {
  uint64_t version;
  uint64_t epoch;
  uint64_t cta;
  uint64_t begin_ns;
  uint64_t end_ns;
  uint64_t first_work_ns;
  uint64_t last_work_begin_ns;
  uint64_t last_work_end_ns;
  uint64_t last_phase;
  uint64_t last_chunk;
  uint64_t last_tile;
  uint64_t task_count[6];       // W13, ACT, W2, Reduce, None, Exit.
  uint64_t claim_ns[3];         // Success, None, Exit; excludes broadcasts.
  uint64_t ready_probes;
  uint64_t bit_cas_retries;
  uint64_t reduce_cas_attempts;
  uint64_t body_ns[2][5];       // W13/W2: setup, preload, K, output, invalidate.
  uint64_t act_ns;
  uint64_t reduce_ns;
  uint64_t finish_ns;
  uint64_t broadcast_ns;        // Both original task-snapshot CTA syncs.
  uint64_t task_wall_ns[4];     // Includes original completion CTA sync.
  uint64_t reserved;
};
static_assert(sizeof(MegaMoEDiagnosticRecord) == 336);

struct alignas(16) MegaMoEDiagnostic {
  // Volatile shared fields keep per-task accumulation out of GEMM live regs.
  volatile MegaMoEDiagnosticRecord record;
  volatile uint64_t stamp[6];
  volatile uint64_t broadcast_begin;
  volatile uint64_t work_begin;
};
static_assert(sizeof(MegaMoEDiagnostic) == 400);
