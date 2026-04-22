import { readFile } from "fs/promises";
import { fileURLToPath } from "url";

const originalFetch = globalThis.fetch.bind(globalThis);

globalThis.fetch = async (input: RequestInfo | URL, init?: RequestInit) => {
  const url =
    input instanceof URL
      ? input
      : typeof input === "string"
        ? new URL(input)
        : new URL(input.url);

  if (url.protocol === "file:") {
    const body = await readFile(fileURLToPath(url));
    return new Response(body, {
      headers: {
        "Content-Type": "application/wasm",
      },
    });
  }

  return originalFetch(input as RequestInfo, init);
};
