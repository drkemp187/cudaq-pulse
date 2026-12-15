// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// A loop that reads qudit 2 out on a controller of grid 8 and, in the arm on
// the outcome, drives qudit 1 on one of grid 3. The readouts move 200 cycles
// a round, whole steps of 8 but not of 3; the arm's drive starts where the
// outcome reaches qudit 1's controller, rounded up to its grid, so qudit 1's
// line moves 201, 198, 201, 201, 198 cycles. Two rounds that move it alike
// (the fourth and fifth) do not make the loop steady: the sixth round's
// drive starts at 1245, not 1248, and every round where walking every round
// puts it.
// RUN: cudaq-pulse-opt --pulse-schedule-asap %s | FileCheck --dump-input=always %s --check-prefix=ASAP || true
// RUN: cudaq-pulse-opt --pulse-schedule-alap %s | FileCheck --dump-input=always %s --check-prefix=ALAP || true
// RUN: cudaq-pulse-opt --pulse-schedule-asap --pulse-verify %s > /dev/null
// RUN: cudaq-pulse-opt --pulse-schedule-alap --pulse-verify %s > /dev/null
// RUN: cudaq-pulse-opt %s "--pulse-schedule-rcp=max-drives=2 max-readouts=1" --pulse-verify > /dev/null
// RUN: cudaq-pulse-opt %s "--pulse-schedule-rcp=max-drives=2 max-readouts=1 alap" --pulse-verify > /dev/null
// RUN: cudaq-pulse-opt --pulse-schedule-asap %s
// RUN: cudaq-pulse-opt --pulse-schedule-alap %s
// RUN: false

// ASAP-COUNT-5: duration_cycles = 24 : i64, start_cycles = {{(246|447|645|846|1047)}} : i64
// ASAP: duration_cycles = 24 : i64, period_cycles = array<i64: 0>, start_cycles = 1245 : i64
// ASAP: duration_cycles = 24 : i64, start_cycles = 1446 : i64
// ASAP: duration_cycles = 24 : i64, start_cycles = 1647 : i64
// ASAP: duration_cycles = 24 : i64, start_cycles = 1845 : i64
// ASAP: duration_cycles = 24 : i64, start_cycles = 2046 : i64
// ASAP: duration_cycles = 24 : i64, start_cycles = 2247 : i64
// ASAP: duration_cycles = 24 : i64, start_cycles = 2445 : i64
// ALAP: pulse.readout {{.*}}<{duration_cycles = 200 : i64, period_cycles = array<i64: 200>, start_cycles = 0 : i64}>
// ALAP: pulse.drive {{.*}}<{duration_cycles = 24 : i64, period_cycles = array<i64: 126>, start_cycles = 1059 : i64}>
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000, lines = [#pulse.line<drive, qudits = [1], controller = 1>, #pulse.line<readout, qudits = [2], controller = 0>], controllers = [#pulse.controller<grid_cycles = 8, peer_latency_cycles = 45>, #pulse.controller<grid_cycles = 3, peer_latency_cycles = 45>]>} {
  func.func @kernel() {
    %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %q2 = pulse.qudit_alloc {qudit = 2 : i64} : !pulse.qudit
    %d_0, %dt_0 = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %r_0, %rt_0 = pulse.get_readout_line %q2 : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %a = arith.constant 0.3 : f64
    %z = arith.constant 0.0 : f64
    %n24 = arith.constant 24 : i64
    %w24 = pulse.square %n24, %a, %z : i64, f64, f64 -> !pulse.waveform
    %n100 = arith.constant 100 : i64
    %w100 = pulse.square %n100, %a, %z : i64, f64, f64 -> !pulse.waveform
    %n200 = arith.constant 200 : i64
    %w200 = pulse.square %n200, %a, %z : i64, f64, f64 -> !pulse.waveform
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cn = arith.constant 12 : index
    %o:4 = scf.for %i = %c0 to %cn step %c1 iter_args(%d_in = %d_0, %dt_in = %dt_0, %r_in = %r_0, %rt_in = %rt_0) -> (!pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone) {
      %e_in, %et_in = pulse.drive %d_in, %w100, %dt_in : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      %r_out, %rt_out, %m_in = pulse.readout %r_in, %w200, %rt_in, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
      %bit_in = pulse.is_set %m_in : !pulse.measurement -> i1
      %d_out, %dt_out = scf.if %bit_in -> (!pulse.drive_line, !pulse.tone) {
        %f_in, %ft_in = pulse.drive %e_in, %w24, %et_in : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
        scf.yield %f_in, %ft_in : !pulse.drive_line, !pulse.tone
      } else {
        scf.yield %e_in, %et_in : !pulse.drive_line, !pulse.tone
      }
      scf.yield %d_out, %dt_out, %r_out, %rt_out : !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone
    }
    return
  }
}
