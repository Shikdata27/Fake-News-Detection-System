import type { components } from "./schema";

type S = components["schemas"];
export type VerifyResponse = S["VerifyResponse"];
export type HealthResponse = S["HealthResponse"];
export type Evidence = S["FactCheckEvidence"];
export type ErrorCode = S["ErrorCode"];

/** `network` and `unexpected` are client-side: no contract error was received. */
export class ApiError extends Error {
  constructor(readonly code: ErrorCode | "network" | "unexpected", message: string,
    readonly requestId?: string, readonly retryAfter?: number) {
    super(message);
  }
}

const BASE = import.meta.env.VITE_API_URL ?? "";

async function send(path: string, init?: RequestInit): Promise<Response> {
  try {
    return await fetch(BASE + path, init);
  } catch (cause) {
    if (init?.signal?.aborted) throw cause;
    throw new ApiError("network", "The service could not be reached.");
  }
}

async function readVerification(res: Response): Promise<VerifyResponse> {
  const body = await res.json().catch(() => null);
  if (res.ok && body?.schema_version === "1.0") return body as VerifyResponse;
  const error = (body as S["ErrorResponse"] | null)?.error;
  if (error) {
    const wait = Number(res.headers.get("Retry-After")) || undefined;
    throw new ApiError(error.code, error.message, error.request_id, wait);
  }
  throw new ApiError("unexpected", `Unexpected response (HTTP ${res.status}).`);
}

export type Submission =
  | { type: "text"; text: string }
  | { type: "url"; url: string }
  | { type: "pdf"; file: File };

export async function verify(input: Submission): Promise<VerifyResponse> {
  if (input.type === "pdf") {
    const form = new FormData();
    form.append("file", input.file);
    return readVerification(await send("/v1/verify/pdf", { method: "POST", body: form }));
  }
  const body = input.type === "text" ? { text: input.text } : { url: input.url };
  return readVerification(await send("/v1/verify", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  }));
}

export type LatestItem = S["LatestItem"];

export async function latest(signal?: AbortSignal): Promise<LatestItem[]> {
  const res = await send("/v1/latest", { signal });
  const body = await res.json().catch(() => null);
  if (res.ok && Array.isArray(body?.items)) return body.items as LatestItem[];
  const error = (body as S["ErrorResponse"] | null)?.error;
  if (error) throw new ApiError(error.code, error.message, error.request_id);
  throw new ApiError("unexpected", `Unexpected response (HTTP ${res.status}).`);
}

/** 503 still carries a health body, so it is a result and not an error. */
export async function health(signal?: AbortSignal): Promise<HealthResponse> {
  const res = await send("/health", { signal });
  const body = await res.json().catch(() => null);
  if (body?.status) return body as HealthResponse;
  throw new ApiError("unexpected", `Unexpected response (HTTP ${res.status}).`);
}
