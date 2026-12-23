#ifndef OSMOS_TEXT_CHAT_MC5_H
#define OSMOS_TEXT_CHAT_MC5_H

#include "osmos/err.h"
#include <stdbool.h>
#include <stddef.h>

#include "osmos/text/chat.h"
#include "osmos/text/json.h"

#define MCHAT_BOS "<s>"
#define MCHAT_EOS "<|im_end|>"
#define MCHAT_EOS2 "</s>"
#define MCHAT_CALL_OPEN "<function name=\""

bool mchat_render(const Json *messages, const Json *tools, ChatMode mode, JsonBuf *out, char err[OSMOS_ERR]);
bool mchat_render_with(const Json *messages, const Json *branch, const Json *tools, ChatMode mode, JsonBuf *out,
                       char err[OSMOS_ERR]);
bool mchat_parse(const char *text, size_t len, ChatMode mode, const Json *tools, JsonBuf *out, char err[OSMOS_ERR]);
bool mchat_parse_shaped(const char *text, const char *shape, size_t len, ChatMode mode, const Json *tools,
                        JsonBuf *out, char err[OSMOS_ERR]);
void mchat_loose(const char *text, const char *shape, size_t len, ChatMode mode, const Json *tools, JsonBuf *out);
extern const char *const mchat_refused[]; /* special tokens' text a completion can't hold (NULL-terminated) */

#endif

/*
MiniCPM5's chat template (OpenBMB's, the release repo's chat_template.jinja @7fb38b9 - not the GGUF's embedded copy,
whose generation prompt and call checks differ), ported byte for byte as transformers renders it. text only.

mchat_render
  messages (a JSON array: a role and content - a string, text parts or null; an assistant's reasoning_content and
  tool_calls - OpenAI's, or {name, arguments} bare, their arguments an object) and tools (OpenAI function tools, or
  NULL) as the prompt the model reads: <s>; with tools, one system turn - a leading system message's content, then
  "\n\n" and the tools' block (each tool's JSON a line in <tools>, then the template's usage text), or its content
  with <tool_def_sep> replaced by the block, or the block alone (its leading whitespace stripped) - without, a leading
  system message its own turn; each message a ChatML turn (<|im_start|>role\n ... <|im_end|>\n): a user's or a later
  system's content as given; an assistant's reasoning (reasoning_content, or the content's text before its last
  </think>, the think markers and the newlines at its edges stripped) as <think>\n..\n</think>\n\n before its content
  (newlines before it stripped), an empty <think>\n\n</think>\n\n when it has none - every turn's, none dropped - its
  calls after it, each <function name="n"> with each argument <param name="k">v</param> (a string as given, any other
  value its JSON; a value with '<', '&' or a newline in <![CDATA[..]]>), a newline before each but a first with no
  content before it; tool results <tool_response>\n..\n</tool_response> (a non-string content its JSON), consecutive
  ones one user turn; then the generation prompt, <|im_start|>assistant\n<think>\n (not thinking: <think>\n\n</think>
  \n\n). text parts joined as one string (osmos's: the template reads a non-string content as empty - a client's text
  silently gone). false with why: the template's refusals (a call's arguments a non-empty JSON string) and osmos's: an
  image or other non-text part, a call's name or argument key holding a newline, '"' or '<' (its markup), a value
  holding "]]>" where it would be CDATA (the section's end), no messages.

mchat_parse
  a completion - the model's text after the rendered prompt, through its end of turn (MCHAT_EOS) - as the assistant
  message, JSON into out: {"role": "assistant", "content", "reasoning_content", "tool_calls": [{"type": "function",
  "function": {"name", "arguments": a JSON string}}]} - the reasoning before </think> when thinking (the prompt opened
  it), both trimmed; each <function name="n">..</function> a call, its <param name="k">..</param>s: a CDATA
  section's text verbatim, else the text with &lt; &gt; &amp; &quot; &apos; unescaped (vLLM's minicpm5xml parser's),
  read as JSON where that is a value other than a string of a type the tool's schema allows for it (qchat_parse's
  rule) - else the text itself. false with why for a completion out of the format: no end of turn, no </think> when
  thinking, a special token in the text, a call with no name, an unclosed param, CDATA or function, a repeated
  parameter, text after the calls but the newlines between them.

mchat_parse_shaped
  mchat_parse with its markers read from shape and what it gives the text's, as qchat_parse_shaped.
*/
