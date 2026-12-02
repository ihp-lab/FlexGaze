// Constants of the camera model, in a module of their own so that the camera and the parsers it holds as static methods
// read them without importing each other.

/** The numbers of distortion coefficients OpenCV uses: k1 k2 p1 p2 [k3 [k4 k5 k6 [s1 s2 s3 s4 [tx ty]]]]. */
export const DISTORTION_COUNTS: readonly [4, 5, 8, 12, 14] = Object.freeze([4, 5, 8, 12, 14] as const);

/** The diagonal of 35 mm film in millimeters, by which 35 mm equivalent focal lengths are defined. */
export const FILM_DIAGONAL_MM = 43.27;
