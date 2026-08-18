namespace Celeste.Mod.RL;

[SettingName("modoptions_rlmodule_title")]
public sealed class RLSettings : EverestModuleSettings {
    [SettingRange(1, 65535)]
    public int Port { get; set; } = 7777;

    // The benchmark always enables this; the property is retained for the graphics hooks.
    public bool SimplifiedGraphics { get; set; } = true;
    public int? SimplifiedLighting { get; set; } = 10;
    public int? SimplifiedBloomBase { get; set; } = 0;
    public int? SimplifiedBloomStrength { get; set; } = 1;
    public bool SimplifiedDustSpriteEdge { get; set; } = true;
    public bool SimplifiedScreenWipe { get; set; } = true;
    public bool SimplifiedColorGrade { get; set; } = true;
    public bool SimplifiedBackgroundTiles { get; set; } = false;
    public bool SimplifiedBackdrop { get; set; } = true;
    public bool SimplifiedDecal { get; set; } = true;
    public bool SimplifiedParticle { get; set; } = true;
    public bool SimplifiedDistort { get; set; } = true;
    public bool SimplifiedMiniTextbox { get; set; } = true;
    public bool SimplifiedLightningStrike { get; set; } = true;
    public bool SimplifiedClutteredEntity { get; set; } = true;
    public bool SimplifiedHud { get; set; } = true;
    public bool SimplifiedWavedEdge { get; set; } = true;
    public bool SimplifiedSpikes { get; set; } = true;
    public SimplifiedGraphicsFeature.SolidTilesStyle simplifiedSolidTilesStyle;
    public SimplifiedGraphicsFeature.SolidTilesStyle SimplifiedSolidTilesStyle {
        get => simplifiedSolidTilesStyle;
        set => simplifiedSolidTilesStyle = value;
    }
}
