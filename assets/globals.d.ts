// Globals shared by the page's classic scripts.

/** Crop-sensitivity curves by dataset, by family ("crop-scale", "center-shift") and by method, as
 *  [x, mean angular error in degrees] pairs. */
type SensitivityData = Record<string, Record<string, Record<string, [number, number][]>>>;

interface Window {
  /** Set by assets/data/sensitivity.js, read by assets/js/sensitivity-chart.js. */
  FLEXGAZE_SENSITIVITY?: SensitivityData;
}
