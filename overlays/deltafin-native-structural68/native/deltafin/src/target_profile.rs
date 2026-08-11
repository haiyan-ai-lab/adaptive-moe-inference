//! Target execution profiles expressed in original K3 physical layer IDs.
//!
//! A structural profile must never renumber layers: provider caches, spine
//! weights, routed experts, telemetry, and DSpark auxiliary taps all use the
//! checkpoint's original 0-based layer identity.  The compressed ordinal is
//! metadata only and is never accepted at a provider boundary.

use crate::error::{DeltafinError, Result};

pub const K3_PHYSICAL_LAYER_COUNT: usize = 93;
pub const DSPARK_TARGET_PHYSICAL_LAYERS: [u32; 5] = [2, 23, 47, 71, 89];

const STRUCTURAL68_PHYSICAL_LAYERS: [u32; 68] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 17, 18, 19, 20, 21, 22, 23, 24, 33, 34, 35, 36, 44,
    45, 46, 47, 48, 53, 54, 55, 56, 57, 58, 59, 60, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 74,
    75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92,
];

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum TargetProfile {
    Full93,
    Structural68,
}

impl TargetProfile {
    pub fn parse(value: Option<&str>) -> Result<Self> {
        match value
            .unwrap_or("full93")
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "" | "full93" => Ok(Self::Full93),
            "structural68" => Ok(Self::Structural68),
            _ => Err(DeltafinError::new(
                "K3_TARGET_PROFILE must be full93 or structural68",
            )),
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Full93 => "full93",
            Self::Structural68 => "structural68",
        }
    }

    /// Stable component of target-state reuse identity. Changing profiles
    /// must invalidate every published KDA/MLA boundary from the old profile.
    pub const fn identity_tag(self) -> u32 {
        match self {
            Self::Full93 => 0x4639_3301,
            Self::Structural68 => 0x5336_3801,
        }
    }
}

#[derive(Debug, Clone, Eq, PartialEq)]
pub struct TargetLayerRoster {
    profile: TargetProfile,
    physical_layers: Box<[u32]>,
    physical_to_ordinal: [Option<u32>; K3_PHYSICAL_LAYER_COUNT],
    kda_count: usize,
    mla_count: usize,
}

impl TargetLayerRoster {
    pub fn new(profile: TargetProfile) -> Result<Self> {
        let physical_layers: Box<[u32]> = match profile {
            TargetProfile::Full93 => (0_u32..K3_PHYSICAL_LAYER_COUNT as u32).collect(),
            TargetProfile::Structural68 => STRUCTURAL68_PHYSICAL_LAYERS.into(),
        };
        let mut physical_to_ordinal = [None; K3_PHYSICAL_LAYER_COUNT];
        let mut previous = None;
        let mut kda_count = 0;
        let mut mla_count = 0;
        for (ordinal, &physical) in physical_layers.iter().enumerate() {
            let index = usize::try_from(physical)
                .map_err(|_| DeltafinError::new("target physical layer does not fit usize"))?;
            if index >= K3_PHYSICAL_LAYER_COUNT
                || previous.is_some_and(|last| physical <= last)
                || physical_to_ordinal[index].is_some()
            {
                return Err(DeltafinError::new(
                    "target profile layers must be sorted, unique, and inside 0..93",
                ));
            }
            physical_to_ordinal[index] = Some(ordinal as u32);
            previous = Some(physical);
            if target_layer_uses_mla(physical) {
                mla_count += 1;
            } else {
                kda_count += 1;
            }
        }
        if physical_layers.first().copied() != Some(0)
            || physical_layers.last().copied() != Some(92)
        {
            return Err(DeltafinError::new(
                "target profile must preserve physical layers 0 and 92",
            ));
        }
        let roster = Self {
            profile,
            physical_layers,
            physical_to_ordinal,
            kda_count,
            mla_count,
        };
        DSparkTapMap::for_roster(&roster)?;
        Ok(roster)
    }

    pub const fn profile(&self) -> TargetProfile {
        self.profile
    }

    pub fn physical_layers(&self) -> &[u32] {
        &self.physical_layers
    }

    pub fn active_count(&self) -> usize {
        self.physical_layers.len()
    }

    pub fn skipped_count(&self) -> usize {
        K3_PHYSICAL_LAYER_COUNT - self.active_count()
    }

    pub const fn kda_count(&self) -> usize {
        self.kda_count
    }

    pub const fn mla_count(&self) -> usize {
        self.mla_count
    }

    pub fn first(&self) -> Option<u32> {
        self.physical_layers.first().copied()
    }

    pub fn last(&self) -> Option<u32> {
        self.physical_layers.last().copied()
    }

    pub fn contains(&self, physical: u32) -> bool {
        usize::try_from(physical)
            .ok()
            .and_then(|index| self.physical_to_ordinal.get(index))
            .is_some_and(Option::is_some)
    }

    pub fn ordinal_of(&self, physical: u32) -> Option<u32> {
        usize::try_from(physical)
            .ok()
            .and_then(|index| self.physical_to_ordinal.get(index))
            .copied()
            .flatten()
    }

    pub fn physical_at(&self, ordinal: usize) -> Option<u32> {
        self.physical_layers.get(ordinal).copied()
    }

    pub fn successor_of(&self, physical: u32) -> Option<u32> {
        self.ordinal_of(physical)
            .and_then(|ordinal| self.physical_at(ordinal as usize + 1))
    }
}

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub struct DSparkTapMap {
    compressed_ordinals: [u32; DSPARK_TARGET_PHYSICAL_LAYERS.len()],
}

impl DSparkTapMap {
    pub fn for_roster(roster: &TargetLayerRoster) -> Result<Self> {
        let mut compressed_ordinals = [0; DSPARK_TARGET_PHYSICAL_LAYERS.len()];
        for (index, physical) in DSPARK_TARGET_PHYSICAL_LAYERS.into_iter().enumerate() {
            compressed_ordinals[index] = roster.ordinal_of(physical).ok_or_else(|| {
                DeltafinError::new(format!(
                    "target profile {} prunes required DSpark tap layer {physical}",
                    roster.profile().name()
                ))
            })?;
        }
        Ok(Self {
            compressed_ordinals,
        })
    }

    pub const fn physical_layers(&self) -> [u32; 5] {
        DSPARK_TARGET_PHYSICAL_LAYERS
    }

    pub const fn compressed_ordinals(&self) -> [u32; 5] {
        self.compressed_ordinals
    }
}

#[derive(Debug)]
pub struct TargetLayerCursor<'a> {
    roster: &'a TargetLayerRoster,
    next_ordinal: usize,
}

impl<'a> TargetLayerCursor<'a> {
    pub const fn new(roster: &'a TargetLayerRoster) -> Self {
        Self {
            roster,
            next_ordinal: 0,
        }
    }

    pub fn next_physical_layer(&self) -> Option<u32> {
        self.roster.physical_at(self.next_ordinal)
    }

    pub fn complete(&mut self, physical: u32) -> Result<()> {
        let expected = self
            .next_physical_layer()
            .ok_or_else(|| DeltafinError::new("target profile cursor is already complete"))?;
        if physical != expected {
            return Err(DeltafinError::new(format!(
                "target profile expected physical layer {expected}, got {physical}",
            )));
        }
        self.next_ordinal += 1;
        Ok(())
    }

    pub fn is_complete(&self) -> bool {
        self.next_ordinal == self.roster.active_count()
    }
}

const fn target_layer_uses_mla(layer: u32) -> bool {
    let ordinal = layer + 1;
    ordinal == K3_PHYSICAL_LAYER_COUNT as u32 || ordinal % 4 == 0
}
