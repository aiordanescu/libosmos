#ifndef OSMOS_TEXT_CHAT_MUSE_H
#define OSMOS_TEXT_CHAT_MUSE_H

#include "osmos/err.h"
#include <stdbool.h>
#include <stddef.h>

#include "osmos/text/json.h"

/* Meta Muse-Glimmer-1.5 ATEM Harmony chat framing (meta-models/Muse-Glimmer-1.5-30B chat_template.jinja). */
#define MUSECHAT_BOS "<|begin_of_text|>"
#define MUSECHAT_EOS "<|end_of_text|>"
#define MUSECHAT_EOM "<|eom|>"
#define MUSECHAT_EOT "<|eot|>"
#define MUSECHAT_START "<|start|>"
#define MUSECHAT_MSG "<|message|>"
#define MUSECHAT_IMAGE_START "<|image_start|>"
#define MUSECHAT_IMAGE_END "<|image_end|>"
#define MUSECHAT_IMAGE_PAD "<|patch|>"
#define MUSECHAT_IMAGE MUSECHAT_IMAGE_START MUSECHAT_IMAGE_PAD MUSECHAT_IMAGE_END
#define MUSECHAT_VIDEO_PAD "<|video|>"

#define MUSECHAT_CALLS_OPEN "<atem:function_calls>"
#define MUSECHAT_CALLS_CLOSE "</atem:function_calls>"
#define MUSECHAT_INVOKE_OPEN "<atem:invoke name=\""
#define MUSECHAT_INVOKE_CLOSE "</atem:invoke>"
#define MUSECHAT_PARAM_OPEN "<atem:parameter name=\""
#define MUSECHAT_PARAM_CLOSE "</atem:parameter>"

typedef enum MuseBlock
{
  MUSE_BLOCK_SELF,       /* <|start|>assistant to=self<|message|> (reasoning) */
  MUSE_BLOCK_COMMENTARY, /* <|start|>assistant to=commentary<|message|> (visible pre-tool update) */
  MUSE_BLOCK_TOOL,       /* <|start|>assistant to=<func><|message|> (ATEM tool call) */
  MUSE_BLOCK_USER,       /* <|start|>assistant to=user<|message|> (final answer) */
  MUSE_BLOCK_END,        /* <|eot|> or <|end_of_text|> */
} MuseBlock;

#define MUSECHAT_HOLD (-1L)

/* effort: "low" (8), "medium" (32), "high" (256), "xhigh" (512; default when NULL). */
bool musechat_render(const Json *messages, const Json *tools, const Json *response_format, const char *effort,
                     JsonBuf *out, char err[OSMOS_ERR]);
/* branch / btools / bresponse_format: the client's own messages, tools, and response_format (osmos-api's shape render
   passes its strings defused in messages, tools, and response_format); escapes are placed from the branch guides so
   both renders keep identical length */
bool musechat_render_with(const Json *messages, const Json *branch, const Json *tools, const Json *btools,
                          const Json *response_format, const Json *bresponse_format, const char *effort, JsonBuf *out,
                          char err[OSMOS_ERR]);

/* Parse completion starting after "<|start|>assistant" through <|eot|> or <|end_of_text|>. */
bool musechat_parse(const char *text, size_t len, const Json *tools, JsonBuf *out, char err[OSMOS_ERR]);
bool musechat_parse_shaped(const char *text, const char *shape, size_t len, const Json *tools, JsonBuf *out,
                           char err[OSMOS_ERR]);
void musechat_loose(const char *text, const char *shape, size_t len, JsonBuf *out);
void musechat_loose_with(const char *text, const char *shape, size_t len, const Json *tools, JsonBuf *out);

/* Streaming boundary classifier for tools/api/answer.c. Returns consumed header bytes, or MUSECHAT_HOLD. */
long musechat_header(const char *p, size_t n, MuseBlock *kind);

extern const char *const musechat_refused[]; /* NULL-terminated special tokens refused inside plain payloads */

#endif
