# ==============================================================================
#  SHARED HELPER — OBSERVABILITY IN ONE LINE
# ==============================================================================
#
#  WHAT IS OBSERVABILITY?
#     Being able to see what your program actually did, from the outside, after
#     it ran. Not "did it crash?" — but "what went in, what came out, how long
#     did it take, and how much did it cost?"
#     A print() tells you something happened. Observability RECORDS it somewhere
#     you can search, compare and share.
#
#  WHERE THIS IS USED: DAY 3 ONWARDS, WHEREVER AN LLM IS CALLED
#     Days 1 and 2 run entirely on your own machine — pandas, spaCy, Word2Vec,
#     attention worked out in numpy. Those steps are fully determined by code you
#     can read in ten seconds, so tracing them adds noise and teaches nothing.
#     Observability earns its place the moment a call leaves your machine and a
#     MODEL decides the answer: from Day 3, where you suddenly care about the
#     prompt, the response, the tokens and the cost.
#     By Day 8, when agents call other agents, a trace is the only practical way
#     to work out what happened.
#
#  THE RULE OF THUMB
#     Wrap LLM calls, retrieval steps and agent decisions. Do not wrap ordinary
#     local computation — a print() is a better tool for that.
#
#  THE TWO PIECES
#     OPENTELEMETRY  the industry standard for COLLECTING traces. Vendor-neutral,
#                    so the same code can send data anywhere.
#     LANGFUSE       where we VIEW them. It speaks OpenTelemetry, and it also
#                    understands LLM-specific things like tokens and cost, which
#                    matters from Day 3 onwards.
#
#  HOW A LESSON USES THIS — one import, one "with" line:
#
#       from observability import observe
#
#       with observe("tokenization", sentence=text) as step:
#           tokens = word_tokenize(text)
#           step.result(count=len(tokens))
#
#     The step.result() line is optional. The minimum is a single "with".
#
#  IT MUST NEVER BREAK A LESSON
#     Classroom wifi fails, keys expire, and people run this on a plane. So every
#     function here is wrapped so that if anything goes wrong, the lesson still
#     runs normally and simply is not traced. Teaching material that crashes
#     because a telemetry server is unreachable would be worse than useless.
#     Set OBSERVABILITY_ENABLED=false in .env to switch it off entirely.
# ==============================================================================

import atexit                                          # lets us run code when the script finishes
import logging                                         # lets us control what libraries print
import os                                              # lets us read settings from the environment
import time                                            # lets us measure how long things take
from contextlib import contextmanager                  # the tool for building "with" blocks

from dotenv import load_dotenv                         # reads the hidden .env file

load_dotenv()                                          # load settings so the keys are available

# ------------------------------------------------------------------------------
#  Keep the classroom output clean
# ------------------------------------------------------------------------------
#  If the network is down or Langfuse is unreachable, OpenTelemetry retries in the
#  background and prints connection warnings. That is correct behaviour for a
#  server, but alarming in a classroom where the lesson itself is working fine.
#  We silence those loggers: tracing is a convenience here, never the point.
for _noisy in ("opentelemetry", "langfuse", "httpx", "httpcore", "backoff"):   # the chatty libraries
    logging.getLogger(_noisy).setLevel(logging.CRITICAL)   # only truly fatal messages get through

#  Do not let a dead network hold the lesson open at the end.
os.environ.setdefault("OTEL_BSP_EXPORT_TIMEOUT", "3000")    # give up sending after 3 seconds
os.environ.setdefault("OTEL_BSP_SCHEDULE_DELAY", "1000")    # and try to send once a second

# ------------------------------------------------------------------------------
#  Work out whether tracing should be on at all
# ------------------------------------------------------------------------------
_enabled = os.environ.get("OBSERVABILITY_ENABLED", "false").lower() == "true"   # the master switch
_has_keys = bool(os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY"))   # keys present?

_client = None                                         # the Langfuse client, created only if needed
_failed = False                                        # remembers if setup failed, so we stop retrying
_last_trace_url = None                                 # the link to the most recently recorded step


def _get_client():                                     # fetch (or create) the client, safely
    global _client, _failed                            # we update these module-level values
    if _failed or not _enabled or not _has_keys:       # switched off, no keys, or already broken
        return None                                    # so do nothing at all
    if _client is None:                                # first time we have been asked
        try:                                           # setting up might fail for many reasons
            from langfuse import get_client            # imported lazily so lessons start fast
            _client = get_client()                     # reads LANGFUSE_* from the environment
        except Exception:                              # any failure whatsoever
            _failed = True                             # remember, and never try again this run
            return None                                # carry on untraced
    return _client                                     # hand back the working client


class _Step:                                           # what a "with observe(...)" block hands you
    """A single recorded step. Call .result(...) to attach what came out."""

    def __init__(self, span):                          # created with the underlying span, or None
        self._span = span                              # None when tracing is off

    def result(self, **outputs):                       # record what this step produced
        if self._span is None:                         # tracing is off
            return                                     # so quietly do nothing
        try:                                           # never let telemetry break a lesson
            self._span.update(output=outputs)          # attach the outputs to the trace
        except Exception:                              # any failure at all
            pass                                       # ignore it and carry on


@contextmanager
def observe(name, **inputs):
    """
    Record one step of a lesson.

        with observe("tokenization", sentence=text) as step:
            tokens = word_tokenize(text)
            step.result(count=len(tokens))

    `name`    what to call this step in Langfuse
    `inputs`  anything you want recorded as the step's input
    """
    client = _get_client()                             # is tracing available?
    started = time.time()                              # note the start time either way

    if client is None:                                 # tracing is off or unavailable
        yield _Step(None)                              # hand back a do-nothing step
        return                                         # and we are finished

    span = None                                        # the span we are about to open
    try:                                               # opening a span might fail
        span_context = client.start_as_current_observation(name=name, as_type="span")   # open it
        span = span_context.__enter__()                # enter the span manually so we control exit
        if inputs:                                     # if the caller gave us inputs
            span.update(input=inputs)                  # record them
    except Exception:                                  # anything went wrong
        yield _Step(None)                              # fall back to an untraced step
        return                                         # and carry on

    global _last_trace_url                             # we remember the most recent trace link
    try:                                               # ask for the link WHILE the span is open
        _last_trace_url = client.get_trace_url()       # asking after it closes would fail
    except Exception:                                  # ignore any failure
        pass                                           # we simply will not have a link

    try:                                               # now run the lesson's actual code
        yield _Step(span)                              # hand the step to the "with" block
    except Exception as error:                         # the lesson's code raised
        try:                                           # try to record the failure
            span.update(level="ERROR", status_message=str(error)[:200])   # mark the span failed
        except Exception:                              # even that failed
            pass                                       # give up quietly
        raise                                          # re-raise so the lesson still reports the error
    finally:                                           # always close the span
        try:                                           # closing might fail if the network died
            span.update(metadata={"seconds": round(time.time() - started, 3)})   # record the duration
            span_context.__exit__(None, None, None)    # close the span properly
        except Exception:                              # ignore any closing failure
            pass                                       # the lesson has already finished its work


def trace_url():
    """
    A link to the most recent trace, or None if tracing is off.

    Call this AFTER a `with observe(...)` block. The link is captured while the
    step is still open, because Langfuse cannot answer once it has closed.
    """
    return _last_trace_url                             # whatever the last step recorded


def status():
    """A one-line, human-readable description of whether tracing is on."""
    if not _enabled:                                   # the master switch is off
        return "observability OFF (set OBSERVABILITY_ENABLED=true in .env to turn it on)"
    if not _has_keys:                                  # switched on but no credentials
        return "observability ON but no Langfuse keys found in .env - running untraced"
    if _get_client() is None:                          # credentials present but setup failed
        return "observability ON but Langfuse could not start - running untraced"
    #  We deliberately do NOT test the network here: that would slow every lesson
    #  down. If Langfuse turns out to be unreachable, sending fails quietly in the
    #  background and the lesson is unaffected.
    return "observability ON - sending steps to Langfuse"   # configured and ready


@atexit.register                                       # run this automatically when the script ends
def _flush_at_exit():                                  # make sure nothing is left unsent
    if _client is not None:                            # only if we ever created a client
        try:                                           # sending might fail
            _client.flush()                            # push any queued traces to Langfuse
        except Exception:                              # ignore any failure
            pass                                       # the lesson is over either way
