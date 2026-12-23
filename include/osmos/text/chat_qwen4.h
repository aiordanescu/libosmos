#ifndef OSMOS_CHAT_QWEN4_H
#define OSMOS_CHAT_QWEN4_H

#include "osmos/err.h"
#include <stdbool.h>
#include <stddef.h>

#include "osmos/text/chat.h"
#include "osmos/text/chat_qwen.h"
#include "osmos/text/json.h"

/* Qwen4's chat protocol (encoding_qwen4.py): leading effort/tools system turn, verbatim system/developer/user/tool
   turns (with consecutive tool runs reordered by tool_call_id), tight <think>...</think> on assistant turns,
   <tool_call>/<function=...>/<parameter=...> calls; completion parsing shares qchat_parse_shaped. */

bool q4chat_render(const Json *messages, const Json *tools, ChatMode mode, const char *effort, bool preserve,
                   JsonBuf *out, char err[OSMOS_ERR]);
bool q4chat_render_with(const Json *messages, const Json *branch, const Json *tools, ChatMode mode, const char *effort,
                        bool preserve, JsonBuf *out, char err[OSMOS_ERR]);
/* compute message render order (size messages->n) matching q4chat_render_with's tool-result reordering */
bool q4chat_message_order(const Json *messages, size_t *order, char err[OSMOS_ERR]);

#endif
