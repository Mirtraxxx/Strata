#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::core {

/// Host-side sampling state for switching temperature at Qwen-style thinking boundaries.
/// All methods run outside captured CUDA graphs.
struct ThinkTempState {
    static constexpr int32_t kDefaultThinkStartId = 248068;
    static constexpr int32_t kDefaultThinkEndId = 248069;

    bool active = false;
    bool in_think = false;
    int32_t think_start_id = kDefaultThinkStartId;
    int32_t think_end_id = kDefaultThinkEndId;
    float base_temp = 0.0f;
    float think_temp = -1.0f;

    ThinkTempState() = default;

    ThinkTempState(float base, float think, int32_t start = kDefaultThinkStartId,
                   int32_t end = kDefaultThinkEndId, bool greedy = false) {
        configure(base, think, start, end, greedy);
    }

    void configure(float base, float think, int32_t start = kDefaultThinkStartId,
                   int32_t end = kDefaultThinkEndId, bool greedy = false) {
        base_temp = base;
        think_temp = think;
        think_start_id = start;
        think_end_id = end;
        active = !greedy && think_temp > 0.0f && base_temp > 0.0f && think_temp != base_temp;
        in_think = false;
    }

    template <typename Token>
    void init_from_prompt(const Token* ids, size_t n) {
        in_think = false;
        if (ids == nullptr) return;
        for (size_t i = 0; i < n; ++i) update((int64_t) ids[i]);
    }

    float current_temp() const {
        return active && in_think ? think_temp : base_temp;
    }

    int trim_window_for_transition(const int32_t* outv, int a) const {
        if (!active || outv == nullptr || a <= 0) return a;
        const int32_t boundary = in_think ? think_end_id : think_start_id;
        for (int j = 0; j < a; ++j)
            if (outv[j] == boundary) return j;
        return a;
    }

    bool advance(const int32_t* toks, int n) {
        bool changed = false;
        if (toks != nullptr)
            for (int i = 0; i < n; ++i) {
                const bool before = in_think;
                update((int64_t) toks[i]);
                changed = changed || before != in_think;
            }
        return changed;
    }

private:
    void update(int64_t token) {
        if (token == think_start_id) in_think = true;
        else if (token == think_end_id) in_think = false;
    }
};

} // namespace strata::core
