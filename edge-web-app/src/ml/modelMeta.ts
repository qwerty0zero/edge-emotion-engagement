import type { ModelMeta } from "./types";

export const loadModelMeta = async (): Promise<ModelMeta> => {
  const res = await fetch("/models/model_meta.json");
  if (!res.ok) {
    throw new Error(`Failed to fetch model_meta.json: HTTP ${res.status}`);
  }
  return (await res.json()) as ModelMeta;
};
