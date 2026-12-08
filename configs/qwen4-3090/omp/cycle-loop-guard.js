// Cycle-aware tool-call & thinking repetition loop guard for Oh My Pi (omp).
//
// Catches what omp's built-in single-step toolCallLoopGuard misses:
//   - Multi-step repeating tool cycles: A->A->A, A->B->A->B->A->B,
//     A->B->C->A->B->C->A->B->C, and 4-step cycles.
//   - Mid-stream verbatim repetition loops inside <think> / reasoning text.
//
// Escalation ladder:
//   Strike 1: Block the repeated tool call with a blunt corrective reason so
//             the model can diagnose why state isn't changing and recover.
//   Strike 2: Block and call ctx.abort() to stop burning GPU immediately.

const EXEMPT_TOOLS = new Set([
  "wait",
  "job",
  "irc",
  "todo",
  "todo_write",
  "ask",
]);

const MAX_CYCLE_PERIOD = 4;
const REQUIRED_REPEATS = 3;
const HISTORY_LIMIT = 40;
const RECOVERY_DISTINCT_CALLS = 4;
const MAX_STRIKES = 2;

export function stableStringify(value) {
  if (value === null || value === undefined) return String(value);
  if (typeof value !== "object") return JSON.stringify(value);
  if (Array.isArray(value)) {
    return "[" + value.map(stableStringify).join(",") + "]";
  }
  const keys = Object.keys(value).sort();
  return "{" + keys.map((k) => JSON.stringify(k) + ":" + stableStringify(value[k])).join(",") + "}";
}

export function summarizeCall(toolName, input) {
  if (toolName === "bash" && input && typeof input.command === "string") {
    const cmd = input.command.replace(/\s+/g, " ").trim();
    return `bash(${cmd.length > 72 ? cmd.slice(0, 69) + "..." : cmd})`;
  }
  const raw = stableStringify(input ?? {});
  return `${toolName}(${raw.length > 64 ? raw.slice(0, 61) + "..." : raw})`;
}

export function detectCycle(history, maxPeriod = MAX_CYCLE_PERIOD, minRepeats = REQUIRED_REPEATS) {
  const n = history.length;
  for (let period = 1; period <= maxPeriod; period++) {
    const needed = period * minRepeats;
    if (n < needed) continue;
    let matches = true;
    for (let i = 0; i < needed - period; i++) {
      if (history[n - 1 - i].sig !== history[n - 1 - i - period].sig) {
        matches = false;
        break;
      }
    }
    if (matches) {
      const cycleCalls = history.slice(n - period).map((h) => h.label);
      return { period, repeats: minRepeats, cycleCalls };
    }
  }
  return null;
}

export function detectThinkingRepetition(text) {
  if (!text || text.length < 320) return null;
  // Only inspect the tail so cost is O(1) per stream chunk.
  const tail = text.slice(-2400);

  // Check for an exact chunk of length 48..220 repeated 4 times back-to-back at the end.
  for (let len = 48; len <= 220; len++) {
    if (tail.length < len * 4) break;
    const chunk = tail.slice(-len);
    // Ignore pure whitespace/punctuation runs.
    if ((chunk.match(/[a-zA-Z0-9]/g) || []).length < 16) continue;
    let count = 1;
    let pos = tail.length - len;
    while (pos - len >= 0 && tail.slice(pos - len, pos) === chunk) {
      count++;
      pos -= len;
    }
    if (count >= 4) {
      return { kind: "verbatim_chunk", len, repeats: count, sample: chunk.replace(/\s+/g, " ").trim().slice(0, 80) };
    }
  }

  // Also check for >= 5 identical non-trivial lines among the last 10 non-empty lines.
  const lines = tail
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l.length >= 30);
  if (lines.length >= 6) {
    const recent = lines.slice(-10);
    const counts = new Map();
    for (const l of recent) {
      const c = (counts.get(l) || 0) + 1;
      counts.set(l, c);
      if (c >= 5) {
        return { kind: "repeated_line", repeats: c, sample: l.slice(0, 80) };
      }
    }
  }

  // Catch short filler-word thinking stutters (e.g. "hmm — hmm — OK — hmm..." at deep context).
  const recentShort = tail.slice(-360);
  const fillerHits = recentShort.match(/\b(?:hmm+|uh+|um+)\b/gi);
  if (fillerHits && fillerHits.length >= 12) {
    return {
      kind: "filler_stutter",
      repeats: fillerHits.length,
      sample: recentShort.replace(/\s+/g, " ").trim().slice(-80),
    };
  }

  return null;
}

export function createLoopGuardState() {
  return {
    history: [],
    strikes: 0,
    blockedCycleSigs: new Set(),
    uniqueNewSigsSinceStrike: new Set(),
    thinkingAbortedThisTurn: false,
  };
}

export function evaluateToolCall(state, toolName, input) {
  if (!toolName || EXEMPT_TOOLS.has(toolName)) {
    return { action: "allow" };
  }

  const sig = `${toolName}::${stableStringify(input ?? {})}`;
  const label = summarizeCall(toolName, input);

  state.history.push({ sig, label });
  if (state.history.length > HISTORY_LIMIT) {
    state.history.shift();
  }

  const hit = detectCycle(state.history);
  if (!hit) {
    if (state.strikes > 0 && !state.blockedCycleSigs.has(sig)) {
      state.uniqueNewSigsSinceStrike.add(sig);
      if (state.uniqueNewSigsSinceStrike.size >= RECOVERY_DISTINCT_CALLS) {
        state.strikes = 0;
        state.blockedCycleSigs.clear();
        state.uniqueNewSigsSinceStrike.clear();
      }
    }
    return { action: "allow" };
  }

  state.strikes++;
  state.blockedCycleSigs = new Set(state.history.slice(-hit.period).map((h) => h.sig));
  state.uniqueNewSigsSinceStrike.clear();
  // Clear recent history so the model gets a clean slate to change strategy after Strike 1.
  state.history = [];

  const cycleDesc = hit.cycleCalls.join(" -> ");
  if (state.strikes < MAX_STRIKES) {
    return {
      action: "block",
      abort: false,
      strike: state.strikes,
      reason:
        `[CYCLE LOOP GUARD — Strike ${state.strikes}/${MAX_STRIKES}] ` +
        `Blocked repeating ${hit.period}-step tool cycle (${hit.repeats}x): ${cycleDesc}. ` +
        `STOP repeating these commands. Something in your cycle is undoing or overwriting state (for example, a test overwriting an output file) or making no progress. ` +
        `Inspect why state changed, take a genuinely different action to fix the root cause, or wrap up and report your final status.`,
    };
  }

  return {
    action: "abort",
    abort: true,
    strike: state.strikes,
    reason:
      `[CYCLE LOOP GUARD — Strike ${state.strikes}/${MAX_STRIKES}] ` +
      `Aborting run: agent continued looping on ${hit.period}-step cycle (${hit.repeats}x): ${cycleDesc}.`,
  };
}

export default function cycleLoopGuardExtension(pi) {
  if (typeof pi?.setLabel === "function") {
    pi.setLabel("Cycle Loop Guard");
  }

  const state = createLoopGuardState();

  const resetAll = () => {
    state.history = [];
    state.strikes = 0;
    state.blockedCycleSigs.clear();
    state.uniqueNewSigsSinceStrike.clear();
    state.thinkingAbortedThisTurn = false;
  };

  pi.on("agent_start", () => {
    resetAll();
  });

  pi.on("turn_start", () => {
    state.thinkingAbortedThisTurn = false;
  });

  pi.on("tool_call", async (event, ctx) => {
    const decision = evaluateToolCall(state, event?.toolName, event?.input);
    if (decision.action === "allow") return;

    if (decision.abort && typeof ctx?.abort === "function") {
      try {
        ctx.abort();
      } catch {
        // Ignore abort errors; returning block:true still stops the tool call.
      }
    }
    return { block: true, reason: decision.reason };
  });

  pi.on("message_update", async (event, ctx) => {
    if (state.thinkingAbortedThisTurn) return;
    const msg = event?.message;
    if (!msg || msg.role !== "assistant" || !Array.isArray(msg.content)) return;

    // Inspect ONLY thinking blocks so repetitive code/tables in normal text never false-trigger.
    for (const block of msg.content) {
      if (!block || block.type !== "thinking" || typeof block.thinking !== "string") continue;
      const rep = detectThinkingRepetition(block.thinking);
      if (rep) {
        state.thinkingAbortedThisTurn = true;
        if (typeof ctx?.abort === "function") {
          try {
            ctx.abort();
          } catch {
            // ignore
          }
        }
        return;
      }
    }
  });
}
