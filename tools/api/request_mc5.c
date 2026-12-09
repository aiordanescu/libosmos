#include <stdlib.h>
#include <string.h>

#include "dialect.h"
#include "osmos/err.h"

/* MiniCPM5's reader: the messages as its template takes them (request_messages: `reasoning` as reasoning_content, a
   call's JSON-string arguments parsed into an object - the template refuses them as a string), the tools apart. its
   template names no reasoning effort, only thinking on or off (enable_thinking, read by request_read): "none" off,
   "high" on (rig's row's two: tools/install/packs.json), any other level refused, not dropped. every turn's
   reasoning kept (no preserve_thinking: the template drops none) */

bool request_mc5(const Json *body, Request *r, char err[OSMOS_ERR])
{
  const Json *msgs = json_get(body, "messages"), *eff = request_effort(body);
  if (eff && eff->type != JSON_NULL &&
      (eff->type != JSON_STRING || (!json_eq(eff->s, eff->len, "none") && !json_eq(eff->s, eff->len, "high"))))
    return osmos_fail(err, "reasoning_effort: MiniCPM5's template has no effort levels (high: thinking on, none: off)");
  if (!request_messages(msgs, &r->messages, err))
    return false;
  return request_tools(body, &r->tools, err);
}
