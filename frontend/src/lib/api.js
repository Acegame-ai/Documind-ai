const configuredBaseUrl = import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000";
export const API_BASE_URL = configuredBaseUrl.replace(/\/+$/, "");
let getIdToken = async () => null;

export function setApiIdTokenProvider(provider) {
  getIdToken = provider;
}

async function request(path, options = {}, responseType = "json") {
  const headers = new Headers(options.headers || {});
  const target = new URL(`${API_BASE_URL}${path}`, window.location.origin);
  if (
    target.origin === new URL(API_BASE_URL, window.location.origin).origin
  ) {
    const token = await getIdToken();
    if (token) headers.set("Authorization", `Bearer ${token}`);
  }
  let response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, {
      ...options,
      headers,
    });
  } catch {
    throw new Error(
      `Could not connect to DocuMind at ${API_BASE_URL}. Check that the backend is running.`,
    );
  }

  const contentType = response.headers.get("content-type") || "";
  let result = null;
  if (responseType === "blob") {
    result = await response.blob();
  } else if (contentType.includes("application/json")) {
    try {
      result = await response.json();
    } catch {
      throw new Error("The backend returned an unreadable response.");
    }
  } else if (responseType === "text") {
    result = await response.text();
  }

  if (!response.ok) {
    if (response.status === 401) {
      throw new Error("Your session has expired. Sign in again.");
    }
    if (response.status === 403) {
      throw new Error("You do not have access to this document.");
    }
    throw new Error(result?.detail || `The request failed (${response.status}).`);
  }
  return result;
}

export function getHealth() {
  return request("/health");
}

export function listDocuments() {
  return request("/documents");
}

export function getDocumentConversation(filename) {
  return request(
    `/documents/${encodeURIComponent(filename)}/conversation`,
  );
}

export function appendConversationMessage(conversationId, message) {
  return request(
    `/conversations/${encodeURIComponent(conversationId)}/messages`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(message),
    },
  );
}

export function uploadDocument(file) {
  const formData = new FormData();
  formData.append("file", file);
  return request("/documents/upload", {
    method: "POST",
    body: formData,
  });
}

export function askQuestion(question, filenameFilter) {
  return request("/ask", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      question,
      filename_filter: filenameFilter || null,
      n_results: 5,
    }),
  });
}

export function deleteDocument(filename) {
  return request(`/documents/${encodeURIComponent(filename)}`, {
    method: "DELETE",
  });
}

export function summarizeDocument(filename) {
  return request(
    `/documents/${encodeURIComponent(filename)}/summarize`,
    { method: "POST" },
  );
}

function documentUrl(filename, action) {
  return `${API_BASE_URL}/documents/${encodeURIComponent(filename)}/${action}`;
}

export function getDocumentPreviewUrl(filename) {
  return documentUrl(filename, "preview");
}

export function getDocumentDownloadUrl(filename) {
  return documentUrl(filename, "download");
}

export function getDocumentPreviewText(filename) {
  return request(
    `/documents/${encodeURIComponent(filename)}/preview`,
    {},
    "text",
  );
}

export async function getDocumentPreviewBlob(filename) {
  return request(
    `/documents/${encodeURIComponent(filename)}/preview`,
    {},
    "blob",
  );
}

export async function getDocumentDownloadBlob(filename) {
  return request(
    `/documents/${encodeURIComponent(filename)}/download`,
    {},
    "blob",
  );
}
