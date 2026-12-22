/* Internal shared helpers for Meta Muse-Glimmer-1.5 ATEM Harmony chat renderer (chat_muse.c, chat_muse_tools.c). */
#pragma once

#include <stdbool.h>
#include <stddef.h>

#include "osmos/err.h"
#include "osmos/text/json.h"

/* the template's esc / esc_header / esc_attr; the _g forms place the escapes where guide g (the string's branch: the
   client's own text, the same length) has them, so osmos-api's shape render escapes at the text render's bytes */
void muse_esc(JsonBuf *out, const char *s, size_t n);
void muse_esc_header(JsonBuf *out, const char *s, size_t n);
void muse_esc_attr(JsonBuf *out, const char *s, size_t n);
void muse_esc_g(JsonBuf *out, const char *s, size_t n, const char *g, size_t gn);
void muse_esc_header_g(JsonBuf *out, const char *s, size_t n, const char *g, size_t gn);
void muse_esc_attr_g(JsonBuf *out, const char *s, size_t n, const char *g, size_t gn);
/* bv's text when v and bv are strings of one length (bv v's branch twin), else NULL */
const char *muse_guide(const Json *v, const Json *bv);
/* esc() of v's JSON guided by bv's JSON (identical length when bv is v's branch) */
void muse_esc_dump_g(JsonBuf *out, const Json *v, const Json *bv);

/* b*: the branch twins (the client's own text) of tools / the call, or NULL */
bool muse_render_tool_defs(JsonBuf *out, const Json *tools, const Json *btools, char err[OSMOS_ERR]);
bool muse_render_recipients(JsonBuf *out, const Json *tools, const Json *btools, char err[OSMOS_ERR]);
bool muse_render_atem(JsonBuf *out, const Json *tc, const Json *btc, char err[OSMOS_ERR]);
