#ifndef OSMOS_TEXT_CHAT_CASCADE_H
#define OSMOS_TEXT_CHAT_CASCADE_H

#include "osmos/err.h"
#include <stdbool.h>

#include "osmos/text/chat.h"
#include "osmos/text/json.h"

bool cchat_render(const Json *messages, const Json *tools, ChatMode mode, JsonBuf *out, char err[OSMOS_ERR]);
bool cchat_render_with(const Json *messages, const Json *branch, const Json *tools, ChatMode mode, JsonBuf *out,
                       char err[OSMOS_ERR]);

#endif

/*
Cascade 3's chat template (nvidia/Nemotron-Labs-Cascade-3-30B-A3B's chat_template.jinja @69f8b67), ported byte for byte
as transformers renders it. text only. its completions are Qwen's format: qchat_parse reads them.

cchat_render
  messages (a role and content - a string, text parts, or an assistant's null; an assistant's reasoning_content and
  tool_calls) and tools (OpenAI function tools, or NULL) as the prompt the model reads: a system turn always - a leading
  system message's content, the tools' block after it - then each message a ChatML turn: an assistant's reasoning in
  <think>..</think> with no newlines (empty when it has none, its content's own think markers kept), its calls a line
  each; consecutive tool results one tool turn; then <|im_start|>assistant\n<think> (not thinking: <think></think>). a
  scalar that is not a string is written as Python's str (True, None), an object or list as its JSON. text parts are
  joined as one string. false with why: a part that is not text, a user's or tool's content that is no string, a role
  the template has no turn for, a name or key holding the format's markup, no messages.

cchat_render_with
  the same with what the text decides (whether a content holds think markers, where its spaces end) read from branch,
  the client's own messages: osmos-api renders the prompt again with special tokens' text defused, and the two must
  line up byte for byte.
*/
