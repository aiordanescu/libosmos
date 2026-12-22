#pragma once
/* internal helpers shared between engine.c (lifecycle/pipe), engine_cmd.c (IMG/GEN/STOP), and engine_reader.c (stdout) */
#include "api.h"

#define ENGINE_LINE_MAX (4u << 20)      /* cap accumulated stdout line from engine (fail closed on runaway line) */
#define ENGINE_PIPE_IN_BYTES (1024 * 1024)
#define ENGINE_PIPE_OUT_BYTES (256 * 1024)
#define ENGINE_QUIT_WRITE_MS 1000       /* bounded write timeout for QUIT\n so wedged child never deadlocks */
#define ENGINE_STOP_WRITE_MS 5000       /* bounded write timeout for STOP so brief prefill pipe pressure succeeds */
#define ENGINE_WRITE_MS 30000           /* bounded total write timeout for GEN / IMG lines */
#define ENGINE_POLL_SLICE_MS 50         /* poll slice so e->quitting wakes blocked writers promptly */
#define ENGINE_EXIT_WAIT_S 3            /* cap exit wait when child is already dead or still loading */
#define ENGINE_WAIT_SLICE_MS 50         /* poll slice for checking *stops while waiting for child exit */

void engine_end_locked(Engine *e, Run *r, const char *finish, const char *why);
void engine_end(Engine *e, Run *r, const char *finish, const char *why);
Run *engine_find_locked(Engine *e, long long rid);
bool engine_send_msg(Engine *e, const char *msg, size_t w, int timeout_ms, bool allow_during_quit);
void *engine_reader_main(void *arg);
