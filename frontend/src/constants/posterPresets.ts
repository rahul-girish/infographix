import type { Orientation } from "../types";

export interface PosterSizePreset {
  id: string;
  label: string;
  subtitle: string;
  width: number;
  height: number;
  orientation: Orientation;
}

export const POSTER_SIZE_PRESETS: PosterSizePreset[] = [
  {
    id: "a0-landscape",
    label: "A0 Landscape",
    subtitle: "1400 × 990 · ISO √2",
    width: 1400,
    height: 990,
    orientation: "landscape",
  },
  {
    id: "a0-portrait",
    label: "A0 Portrait",
    subtitle: "990 × 1400 · ISO √2",
    width: 990,
    height: 1400,
    orientation: "portrait",
  },
  {
    id: "conf-48x36",
    label: 'Conference 48×36"',
    subtitle: "1440 × 1080 · 4:3",
    width: 1440,
    height: 1080,
    orientation: "landscape",
  },
  {
    id: "conf-36x24",
    label: 'Standard 36×24"',
    subtitle: "1200 × 800 · 3:2",
    width: 1200,
    height: 800,
    orientation: "landscape",
  },
  {
    id: "widescreen-16-9",
    label: "Widescreen 16:9",
    subtitle: "1280 × 720 · Digital",
    width: 1280,
    height: 720,
    orientation: "landscape",
  },
  {
    id: "compact-landscape",
    label: "Compact Landscape",
    subtitle: "1000 × 700 · Classic",
    width: 1000,
    height: 700,
    orientation: "landscape",
  },
  {
    id: "compact-portrait",
    label: "Compact Portrait",
    subtitle: "700 × 1000 · Classic",
    width: 700,
    height: 1000,
    orientation: "portrait",
  },
];

export function matchPresetId(width: number, height: number): string {
  const found = POSTER_SIZE_PRESETS.find((p) => p.width === width && p.height === height);
  return found ? found.id : "custom";
}
