import { afterEach, describe, expect, it, vi } from "vitest";

import {
  listDocuments,
  setApiIdTokenProvider,
} from "./api.js";

afterEach(() => {
  vi.unstubAllGlobals();
  setApiIdTokenProvider(async () => null);
});

describe("authenticated API requests", () => {
  it("adds a bearer token only to the configured API origin", async () => {
    setApiIdTokenProvider(async () => "firebase-id-token");
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(JSON.stringify({ documents: [] }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      }),
    );
    vi.stubGlobal("fetch", fetchMock);

    await listDocuments();

    const [, options] = fetchMock.mock.calls[0];
    expect(options.headers.get("Authorization")).toBe(
      "Bearer firebase-id-token",
    );
  });

  it("returns a clear error for expired sessions", async () => {
    setApiIdTokenProvider(async () => "expired-token");
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue(
        new Response(JSON.stringify({ detail: "expired" }), {
          status: 401,
          headers: { "Content-Type": "application/json" },
        }),
      ),
    );

    await expect(listDocuments()).rejects.toThrow(
      "Your session has expired. Sign in again.",
    );
  });
});
