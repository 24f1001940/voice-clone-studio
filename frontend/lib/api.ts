export type Voice = {
  id: string;
  name: string;
  reference_text: string;
  consent_confirmed: boolean;
  duration_seconds: number;
  created_at: string;
};

export type Artifact = {
  id: string;
  kind: "audio" | "video";
  filename: string;
  media_type: string;
  size_bytes: number;
  created_at: string;
  metadata: Record<string, unknown>;
};

export type Job = {
  id: string;
  kind: string;
  status: "queued" | "running" | "completed" | "failed" | "cancelled";
  progress: number;
  message: string;
  artifact_id?: string | null;
  artifact?: Artifact;
  error?: string | null;
};

export const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://127.0.0.1:8000";

export async function api<T>(path: string, token: string, options: RequestInit = {}): Promise<T> {
  const headers = new Headers(options.headers);
  headers.set("Authorization", `Bearer ${token}`);
  if (options.body && !(options.body instanceof FormData)) headers.set("Content-Type", "application/json");
  const response = await fetch(`${API_URL}${path}`, { ...options, headers, cache: "no-store" });
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(body.detail ?? `Request failed (${response.status})`);
  }
  return response.json() as Promise<T>;
}

export async function downloadUrl(path: string, token: string): Promise<string> {
  const response = await fetch(`${API_URL}${path}`, { headers: { Authorization: `Bearer ${token}` } });
  if (!response.ok) throw new Error(`Download failed (${response.status})`);
  return URL.createObjectURL(await response.blob());
}
