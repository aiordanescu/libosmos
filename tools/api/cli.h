/* CLI argument parsing, argv --api-key scrubbing, and --tokenize subcommand (cli.c) */
#pragma once

#include <stdbool.h>

#include "api.h"

typedef struct ApiCli
{
  bool want_tokenize, want_version, want_help, want_check, no_cache_prompt;
  const char *cfg_path, *model_path, *engine_arg, *port_file;
  const char *host, *port_arg, *ctx_arg;
  const char *kv_tok_arg, *kv_gb_arg, *ka_arg, *body_mb_arg;
  char api_key[API_KEY_MAX]; /* copied from --api-key or OSMOS_API_KEY; argv & env scrubbed */
  bool has_api_key;
  const char *allow[API_ORIGINS_MAX];
  int n_allow;
  const char *allow_hosts[API_HOSTS_MAX];
  int n_allow_hosts;
} ApiCli;

extern const char kApiUsage[];

int cli_die(const char *why);
bool cli_parse(int argc, char **argv, ApiCli *out);
int cli_tokenize(const char *model);
int cli_parse_port(const char *s);
unsigned cli_parse_ctx(const char *s);
