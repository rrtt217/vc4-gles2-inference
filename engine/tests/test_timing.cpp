// Unit tests for TurnTiming / TurnReport: pure prefill subtraction of shader
// compile time, per-token prefill average, TTFT, first-turn startup time, and
// interrupted turn exits.
#include "checks.h"
#include "core/common.h"

#include <chrono>
#include <cmath>
#include <thread>

static void sleep_ms(int ms) {
    std::this_thread::sleep_for(std::chrono::milliseconds(ms));
}

int main() {
    // 1. First turn: startup_ms recorded, shader_ms subtracted from prefill,
    //    prefill_avg computed over pure prefill, ttft_ms covers start -> first token.
    timing_set_proc_t0(Clock::now());
    sleep_ms(12);
    TurnReport r1;
    {
        TurnTiming tt;
        tt.out = &r1;
        sleep_ms(6);               // prep (template + tokenization)
        tt.begin_prefill(4);
        sleep_ms(20);              // prefill wall >= 20 ms
        timing_add_shader_ms(10.0);
        tt.begin_decode();
        tt.mark_first_token();
        tt.generated = 2;
        sleep_ms(10);
    }
    CHECK(r1.startup_ms >= 10.0);
    CHECK_LL(r1.prefill_tokens, 4);
    CHECK(std::fabs(r1.shader_ms - 10.0) < 1e-6);
    CHECK(r1.prefill_s >= 0.005 && r1.prefill_s < 0.05);
    CHECK(std::fabs(r1.prefill_ms_per_token - (r1.prefill_s * 1000.0) / 4.0) < 1e-6);
    CHECK(r1.ttft_ms >= 20.0);
    CHECK(r1.decode_ms_per_token >= 4.0);
    CHECK_LL(r1.generated, 2);
    CHECK(r1.cut == nullptr);

    // 2. Second turn: startup_ms is -1 (only recorded on first prefill),
    //    shader_ms is 0 when no new programs compiled.
    TurnReport r2;
    {
        TurnTiming tt;
        tt.out = &r2;
        tt.begin_prefill(2);
        sleep_ms(8);
        tt.begin_decode();
        tt.mark_first_token();
        tt.generated = 1;
        sleep_ms(4);
    }
    CHECK(r2.startup_ms < 0.0);
    CHECK_LL(r2.prefill_tokens, 2);
    CHECK(std::fabs(r2.shader_ms) < 1e-6);
    CHECK(r2.prefill_s >= 0.004);
    CHECK(r2.ttft_ms >= 4.0);

    // 3. Interrupted during prefill: no TTFT, shader_ms still accounted, cut preserved.
    TurnReport r3;
    {
        TurnTiming tt;
        tt.out = &r3;
        tt.begin_prefill(5);
        sleep_ms(6);
        timing_add_shader_ms(2.5);
        tt.cut = "prefill";
    }
    CHECK(std::fabs(r3.ttft_ms) < 1e-6);
    CHECK(std::fabs(r3.shader_ms - 2.5) < 1e-6);
    CHECK_LL(r3.generated, 0);
    CHECK_STR(r3.cut ? r3.cut : "", "prefill");

    // 4. Shader time exceeding prefill wall clamps pure prefill to 0 (no negative).
    TurnReport r4;
    {
        TurnTiming tt;
        tt.out = &r4;
        tt.begin_prefill(3);
        timing_add_shader_ms(500.0);
        tt.begin_decode();
    }
    CHECK(r4.prefill_s == 0.0);
    CHECK(r4.prefill_ms_per_token == 0.0);

    // 5. Explicit end_prefill() excludes PREFILL_REPEAT replays between first
    //    prefill and begin_decode().
    TurnReport r5;
    {
        TurnTiming tt;
        tt.out = &r5;
        tt.begin_prefill(4);
        sleep_ms(10);
        tt.end_prefill();
        sleep_ms(40);              // simulated PREFILL_REPEAT replays
        tt.begin_decode();
        tt.mark_first_token();
        tt.generated = 2;
        sleep_ms(10);
    }
    CHECK(r5.prefill_s >= 0.008 && r5.prefill_s < 0.030);
    CHECK(r5.decode_ms_per_token >= 4.0 && r5.decode_ms_per_token < 20.0);

    return checks::g_fail ? 1 : 0;
}
