#include "strata/core/think_temp.hpp"

#include <cstdio>

namespace {
int checks = 0;
int failures = 0;

void expect(bool condition, const char* name) {
    ++checks;
    if (!condition) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s\n", name);
    }
}
}

int main() {
    using strata::core::ThinkTempState;
    constexpr int32_t start = ThinkTempState::kDefaultThinkStartId;
    constexpr int32_t end = ThinkTempState::kDefaultThinkEndId;

    const int64_t open_prompt[] = {10, start, 11};
    ThinkTempState open(0.6f, 0.9f);
    open.init_from_prompt(open_prompt, 3);
    expect(open.active && open.in_think && open.current_temp() == 0.9f, "open think prompt selects think temperature");

    const int64_t closed_prompt[] = {10, start, 11, end, 12};
    ThinkTempState closed(0.6f, 0.9f);
    closed.init_from_prompt(closed_prompt, 5);
    expect(!closed.in_think && closed.current_temp() == 0.6f, "closed think prompt selects base temperature");

    ThinkTempState trim(0.6f, 0.9f);
    trim.init_from_prompt(open_prompt, 3);
    const int32_t mid_window[] = {20, end, 21};
    expect(trim.trim_window_for_transition(mid_window, 2) == 1, "trim stops at mid-window end marker");
    expect(trim.advance(mid_window, 2) && !trim.in_think && trim.current_temp() == 0.6f,
           "committing end marker changes temperature state");

    ThinkTempState last(0.6f, 0.9f);
    last.init_from_prompt(open_prompt, 3);
    const int32_t last_boundary[] = {20, end};
    expect(last.trim_window_for_transition(last_boundary, 1) == 1, "boundary at last accepted token needs no trim");
    expect(last.advance(last_boundary, 2) && !last.in_think, "last boundary advances state");

    ThinkTempState greedy(0.6f, 0.9f, start, end, true);
    greedy.init_from_prompt(open_prompt, 3);
    expect(!greedy.active && greedy.current_temp() == 0.6f, "greedy bypass keeps base temperature");
    expect(greedy.trim_window_for_transition(mid_window, 2) == 2, "greedy bypass does not trim");

    ThinkTempState off(0.6f, 0.0f);
    off.init_from_prompt(open_prompt, 3);
    expect(!off.active && off.current_temp() == 0.6f && off.trim_window_for_transition(mid_window, 2) == 2,
           "zero think temperature disables feature");
    ThinkTempState same(0.6f, 0.6f);
    expect(!same.active, "equal temperatures disable feature");
    const int64_t plain_prompt[] = {10, 11, 12};
    ThinkTempState plain(0.6f, 0.9f);
    plain.init_from_prompt(plain_prompt, 3);
    expect(!plain.in_think && plain.current_temp() == 0.6f, "prompt without tags starts outside think");
    ThinkTempState greedy_base(0.0f, 0.9f);
    expect(!greedy_base.active && greedy_base.current_temp() == 0.0f, "zero base temperature disables feature");

    const int64_t repeated_prompt[] = {start, 5, start, 6, end, end};
    ThinkTempState repeated(0.6f, 0.9f);
    repeated.init_from_prompt(repeated_prompt, 6);
    expect(!repeated.in_think, "repeated start and end tags leave final state closed");
    const int32_t repeated_starts[] = {start, 5, start};
    expect(repeated.advance(repeated_starts, 3) && repeated.in_think,
           "repeated start tags keep the state inside think");
    const int32_t repeated_ends[] = {end, end};
    expect(repeated.advance(repeated_ends, 2) && !repeated.in_think,
           "repeated end tags leave the state outside think");

    std::printf("think_temp_test: %d checks, %d failures\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
