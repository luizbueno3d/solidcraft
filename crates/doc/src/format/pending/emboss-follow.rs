//! An Emboss feature's `follow`: its profiles are projected along the sketch's normal onto the
//! faces under them and raised or sunk by the depth along those faces (a ball, a cone, a ring),
//! instead of ending flat (left out when off, the default). Older designs need no
//! transformation: none has the flag, and they build as they did. The last release ignores the
//! flag and builds a flat Emboss from the sketch's plane.
