#ifndef OSMOS_TEXT_CHAT_M5_H
#define OSMOS_TEXT_CHAT_M5_H

#include "osmos/err.h"
#include <stdbool.h>
#include <stddef.h>

#include "osmos/text/json.h"

#define M5CHAT_BOS "<s>"
#define M5CHAT_EOS "</s>"
#define M5CHAT_INST "[INST]"
#define M5CHAT_INST_END "[/INST]"
#define M5CHAT_SYS "[SYSTEM_PROMPT]"
#define M5CHAT_SYS_END "[/SYSTEM_PROMPT]"
#define M5CHAT_TOOLS "[AVAILABLE_TOOLS]"
#define M5CHAT_TOOLS_END "[/AVAILABLE_TOOLS]"
#define M5CHAT_SETTINGS "[MODEL_SETTINGS]"
#define M5CHAT_SETTINGS_END "[/MODEL_SETTINGS]"
#define M5CHAT_THINK "[THINK]"
#define M5CHAT_THINK_END "[/THINK]"
#define M5CHAT_CALLS "[TOOL_CALLS]"
#define M5CHAT_ARGS "[ARGS]"
#define M5CHAT_CALL_ID "[CALL_ID]"
#define M5CHAT_RESULTS "[TOOL_RESULTS]"
#define M5CHAT_RESULTS_END "[/TOOL_RESULTS]"
#define M5CHAT_IMAGE_PAD "[IMG]"

typedef enum M5chatBlock
{
  M5CHAT_BLOCK_THINKING, /* [THINK] */
  M5CHAT_BLOCK_TEXT,     /* plain content (no leading marker) */
  M5CHAT_BLOCK_CALL,     /* [TOOL_CALLS] */
  M5CHAT_BLOCK_END,      /* </s> */
} M5chatBlock;

#define M5CHAT_HOLD (-1L)

bool m5chat_render(const Json *messages, const Json *tools, const char *effort, JsonBuf *out, char err[OSMOS_ERR]);
bool m5chat_render_with(const Json *messages, const Json *branch, const Json *tools, const char *effort, JsonBuf *out,
                        char err[OSMOS_ERR]);
bool m5chat_parse(const char *text, size_t len, JsonBuf *out, char err[OSMOS_ERR]);
bool m5chat_parse_shaped(const char *text, const char *shape, size_t len, JsonBuf *out, char err[OSMOS_ERR]);
void m5chat_loose(const char *text, const char *shape, size_t len, JsonBuf *out);
long m5chat_header(const char *p, size_t n, M5chatBlock *kind);
/* compute message render order (size messages->n) matching m5chat_render_with's tool-result reordering */
bool m5chat_message_order(const Json *messages, size_t *order, char err[OSMOS_ERR]);

extern const char *const m5chat_refused[]; /* special tokens a completion body cannot hold (NULL-terminated) */

#endif

/*
Mistral 5 (Tekken v15 / v15.jinja) chat template and completion parser.

m5chat_render / m5chat_render_with
  renders OpenAI-format messages (system, developer->system, user, assistant, tool) and optional tools into Mistral v15
  framing: <s>, [SYSTEM_PROMPT]...[/SYSTEM_PROMPT], [AVAILABLE_TOOLS]...[/AVAILABLE_TOOLS] and
  [MODEL_SETTINGS]{"reasoning_effort": "<effort>"}[/MODEL_SETTINGS] immediately before the first user turn,
  [INST]...[/INST], [THINK]...[/THINK], [TOOL_CALLS]name[ARGS]{...}</s>, and [TOOL_RESULTS]...[/TOOL_RESULTS].
  effort: "none", "low", "high" (default when NULL), or "max". Consecutive user/assistant turns aggregate as in
  v15.jinja; consecutive tool results sort to match the preceding assistant's tool_calls by tool_call_id/call_id;
  single trailing image in multimodal user/tool content is reordered ahead of preceding text blocks. Fails closed on
  invalid roles, transitions, missing tool_call_ids, unknown effort, or malformed tools/calls.
  branch: un-defused messages used for role/ID/content branching when rendering defused shape text.

m5chat_parse / m5chat_parse_shaped
  parses a completion terminated by </s> (markers read from shape, payloads copied from text): optional leading
  [THINK]...[/THINK] reasoning (plain text without leading [THINK] stays content even if [/THINK] appears later),
  optional content before [TOOL_CALLS], and one or more [TOOL_CALLS]name([CALL_ID]id)?[ARGS]{json_object} calls
  separated only by ASCII whitespace. Fails closed on missing </s>, unclosed [THINK], refused special tokens, invalid
  call JSON, or trailing text after tool calls.

m5chat_header / m5chat_loose
  streaming boundary classifier for tools/api/answer.c ([THINK] -> reasoning, [TOOL_CALLS] / </s> -> done, else text)
  and max_tokens truncation fallback.
*/
