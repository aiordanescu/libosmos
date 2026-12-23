#define _GNU_SOURCE /* memmem */
#include <string.h>

#include "chat_qwen_impl.h"
#include "osmos/text/chat_lfm3.h"

/* LFM3 completion parser (osmos/text/chat_lfm3.h): single-pass delegation to qchat with LFM3's refused token list */

const char *const lchat_refused[] = {
    "<|im_start|>",       LCHAT_EOS,          LCHAT_BOS,            "<|endoftext|>",     "<|pad|>",
    "<|fim_pre|>",        "<|fim_mid|>",      "<|fim_suf|>",        "<|tool_list_start|>", "<|tool_list_end|>",
    "<|tool_call_start|>", "<|tool_call_end|>", "<image>",           NULL};

bool lchat_parse_shaped(const char *text, const char *shape, size_t len, ChatMode mode, const Json *tools,
                        JsonBuf *out, char err[OSMOS_ERR])
{
  return qchat_parse_with_refused(text, shape, len, mode, tools, NULL, lchat_refused, out, err);
}

bool lchat_parse(const char *text, size_t len, ChatMode mode, const Json *tools, JsonBuf *out, char err[OSMOS_ERR])
{
  return lchat_parse_shaped(text, text, len, mode, tools, out, err);
}

void lchat_loose(const char *text, const char *shape, size_t len, ChatMode mode, const Json *tools, JsonBuf *out)
{
  qchat_loose_with_refused(text, shape, len, mode, tools, NULL, lchat_refused, out);
}
