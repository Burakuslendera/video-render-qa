//! What a plan does with a recorded hinge value outside its MuJoCo range.

use serde::{Deserialize, Serialize};

/// What the plan does with a recorded hinge value outside the MuJoCo joint range.
///
/// `Clamp` (the default) writes it at the range edge and counts it (gate `IP03`). `Keep` writes the recorded value
/// as it is: a recording made with soft limits holds values past the range, and that excess is real physics, not
/// an error of the plan. The choice is stored in the plan (`props.joint_range`, only when it is `keep`, so a
/// default plan is byte-for-byte what it was before the option existed) and read back by every consumer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum JointRange {
    /// Limit every hinge to its range.
    #[default]
    Clamp,
    /// Keep the recorded hinge value, in range or not.
    Keep,
}

impl JointRange {
    /// The command line / plan spelling.
    pub fn as_str(self) -> &'static str {
        match self {
            JointRange::Clamp => "clamp",
            JointRange::Keep => "keep",
        }
    }

    /// Parse `clamp` or `keep`.
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "clamp" => Some(JointRange::Clamp),
            "keep" => Some(JointRange::Keep),
            _ => None,
        }
    }

    pub(crate) fn is_clamp(&self) -> bool {
        *self == JointRange::Clamp
    }
}
