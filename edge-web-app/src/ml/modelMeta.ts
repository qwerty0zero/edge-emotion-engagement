import { ENGAGEMENT_CONFIG } from "./engagementEngine";
import type { ModelMeta } from "./types";

export const MODEL_ASSET_VERSION = "v2-5cls";

export const loadModelMeta = async (): Promise<ModelMeta> => {
  const res = await fetch(`/models/model_meta.json?v=${MODEL_ASSET_VERSION}`, {
    cache: "no-cache",
  });
  if (!res.ok) {
    throw new Error(`Failed to fetch model_meta.json: HTTP ${res.status}`);
  }
  const meta = (await res.json()) as ModelMeta;
  const expectedClasses = ENGAGEMENT_CONFIG.emotionWeights.length;
  if (meta.classes.length !== expectedClasses) {
    throw new Error(
      `Incompatible model_meta.json: expected ${expectedClasses} classes, got ${meta.classes.length}. Refresh or clear browser cache.`,
    );
  }
  return meta;
};
