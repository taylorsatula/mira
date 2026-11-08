/**
 * The HTTP transport for one MIRA check-in turn, kept separate from
 * `talkto_mira.ts` so it imports nothing but node builtins and can be probed
 * outside pi's extension runtime.
 *
 * DECLINED-ALTERNATIVE: global `fetch` (replaced 2026-11-08). undici's default
 * headersTimeout is 300 s and cannot be raised without importing `undici`,
 * which does not resolve from an extension's path — pi vendors its own copy.
 * A turn that waited longer than 300 s for response headers therefore died as
 * `TypeError: fetch failed` with `cause.code === "UND_ERR_HEADERS_TIMEOUT"`,
 * halving the documented 600 s ceiling and reporting a server that was reachable
 * and still working as "unreachable". Measured on node v26.8.1: a 310 s header
 * delay against a 600 s `AbortSignal.timeout` fails at 301.5 s. `node:http`
 * imposes no client-side headers timeout, so the deadline below is the only one.
 */

import { request as httpRequest } from "node:http";
import { request as httpsRequest } from "node:https";

/** The wait exceeded its deadline. The server may still be running the turn. */
export class TurnReadTimeout extends Error {
  constructor(timeoutMs: number) {
    super(`no response within ${timeoutMs} ms`);
    this.name = "TurnReadTimeout";
  }
}

/**
 * The socket failed before a response completed. `detail` carries the errno or
 * cause string, which is the part global `fetch` discards behind its uniform
 * `TypeError: fetch failed` wrapper.
 */
export class TurnTransportError extends Error {
  readonly detail: string;

  constructor(detail: string) {
    super(`request failed: ${detail}`);
    this.name = "TurnTransportError";
    this.detail = detail;
  }
}

export interface TurnResponse {
  status: number;
  body: string;
}

function describeSocketError(error: unknown): string {
  if (error instanceof Error) {
    const code = (error as NodeJS.ErrnoException).code;
    return code ? `${code}: ${error.message}` : `${error.name}: ${error.message}`;
  }
  return String(error);
}

/**
 * POST `payload` as JSON and resolve with the status and full body.
 *
 * Rejects with `TurnReadTimeout` once `timeoutMs` elapses with no complete
 * response, and with `TurnTransportError` on any socket-level failure. An
 * already-aborted or later-aborted `signal` destroys the request and rejects
 * with the signal's reason, so the caller can distinguish its own cancellation
 * by checking `signal.aborted` first.
 *
 * Abandoning the wait does not cancel the turn: nothing here reaches the
 * server's handler, which keeps running and commits.
 */
export function postJsonTurn(
  url: string,
  apiKey: string,
  payload: unknown,
  timeoutMs: number,
  signal: AbortSignal
): Promise<TurnResponse> {
  let target: URL;
  try {
    target = new URL(url);
  } catch {
    return Promise.reject(new TurnTransportError(`invalid URL: ${url}`));
  }
  if (target.protocol !== "http:" && target.protocol !== "https:") {
    return Promise.reject(
      new TurnTransportError(`unsupported protocol ${target.protocol} in ${url}`)
    );
  }

  const body = Buffer.from(JSON.stringify(payload), "utf-8");

  return new Promise<TurnResponse>((resolve, reject) => {
    const transport = target.protocol === "https:" ? httpsRequest : httpRequest;
    const request = transport(target, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${apiKey}`,
        "Content-Type": "application/json",
        "Content-Length": body.byteLength,
      },
    });

    let settled = false;
    const timer = setTimeout(() => {
      request.destroy(new TurnReadTimeout(timeoutMs));
    }, timeoutMs);
    // Never hold the process open for a deadline that outlives everything else.
    timer.unref?.();

    const onAbort = () => {
      request.destroy(
        signal.reason instanceof Error ? signal.reason : new Error("aborted")
      );
    };
    if (signal.aborted) {
      onAbort();
    } else {
      signal.addEventListener("abort", onAbort, { once: true });
    }

    const finish = (settle: () => void) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      signal.removeEventListener("abort", onAbort);
      settle();
    };

    request.on("error", (error) => {
      finish(() =>
        reject(
          error instanceof TurnReadTimeout
            ? error
            : new TurnTransportError(describeSocketError(error))
        )
      );
    });

    request.on("response", (response) => {
      const chunks: Buffer[] = [];
      response.on("data", (chunk: Buffer) => chunks.push(chunk));
      response.on("error", (error) => {
        finish(() => reject(new TurnTransportError(describeSocketError(error))));
      });
      response.on("end", () => {
        finish(() =>
          resolve({
            status: response.statusCode ?? 0,
            body: Buffer.concat(chunks).toString("utf-8"),
          })
        );
      });
    });

    request.end(body);
  });
}
