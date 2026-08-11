use deltafin::target_profile::{
    DSPARK_TARGET_PHYSICAL_LAYERS, DSparkTapMap, TargetLayerCursor, TargetLayerRoster,
    TargetProfile,
};

const STRUCTURAL68: [u32; 68] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 17, 18, 19, 20, 21, 22, 23, 24, 33, 34, 35, 36, 44,
    45, 46, 47, 48, 53, 54, 55, 56, 57, 58, 59, 60, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 74,
    75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92,
];

#[test]
fn structural68_roster_preserves_physical_layer_identity() {
    let roster = TargetLayerRoster::new(TargetProfile::Structural68).unwrap();
    assert_eq!(roster.physical_layers(), STRUCTURAL68);
    assert_eq!(roster.active_count(), 68);
    assert_eq!(roster.skipped_count(), 25);
    assert_eq!(roster.kda_count(), 50);
    assert_eq!(roster.mla_count(), 18);
    assert_eq!(roster.first(), Some(0));
    assert_eq!(roster.last(), Some(92));
}

#[test]
fn full93_roster_is_the_identity_schedule() {
    let roster = TargetLayerRoster::new(TargetProfile::Full93).unwrap();
    assert_eq!(roster.active_count(), 93);
    assert_eq!(roster.skipped_count(), 0);
    assert_eq!(roster.kda_count(), 69);
    assert_eq!(roster.mla_count(), 24);
    assert_eq!(roster.physical_layers(), (0_u32..93).collect::<Vec<_>>());
}

#[test]
fn cursor_jumps_over_every_pruned_gap_without_renumbering() {
    let roster = TargetLayerRoster::new(TargetProfile::Structural68).unwrap();
    let mut cursor = TargetLayerCursor::new(&roster);
    let mut observed = Vec::new();
    while let Some(layer) = cursor.next_physical_layer() {
        observed.push(layer);
        cursor.complete(layer).unwrap();
    }
    assert_eq!(observed, STRUCTURAL68);
    assert!(cursor.is_complete());

    let mut fail_closed = TargetLayerCursor::new(&roster);
    assert!(fail_closed.complete(1).is_err());
    assert_eq!(fail_closed.next_physical_layer(), Some(0));
}

#[test]
fn dspark_taps_keep_original_ids_and_publish_compressed_ordinals() {
    let roster = TargetLayerRoster::new(TargetProfile::Structural68).unwrap();
    let taps = DSparkTapMap::for_roster(&roster).unwrap();
    assert_eq!(taps.physical_layers(), DSPARK_TARGET_PHYSICAL_LAYERS);
    assert_eq!(taps.compressed_ordinals(), [2, 19, 28, 47, 64]);
}

#[test]
fn profile_parser_and_identity_are_fail_closed() {
    assert_eq!(TargetProfile::parse(None).unwrap(), TargetProfile::Full93);
    assert_eq!(
        TargetProfile::parse(Some("structural68")).unwrap(),
        TargetProfile::Structural68
    );
    assert!(TargetProfile::parse(Some("64")).is_err());
    assert_ne!(
        TargetProfile::Full93.identity_tag(),
        TargetProfile::Structural68.identity_tag()
    );
}
