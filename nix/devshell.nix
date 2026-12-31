# `nix develop`: the pinned `bend`, which checks, runs and compiles the port
# (`bend bend/Everything.bend`, `bend FILE.bend -o OUT`). corepkgs has no
# plain `mkShell` (its `mkDevShell` adds process-compose and service
# directories), so the shell is the derivation such a `mkShell` makes. No C
# compiler of its own: Bend brings the clang it compiles with. $BENDTT names
# BendTT's kernel, so `bend FILE.bend --verdict` works here as well.
#
# The IC's GPU loop (P8 N5, bend/effs/ic.comp): glslang, which genic.bend
# compiles the shader with; Vulkan's headers, which Bend's clang finds on
# $CPATH; and the Vulkan loader, which ic.c opens at run time when
# TELOMARE_IC_LOOP=gpu, named by $TELOMARE_VULKAN. All from the lean input's
# nixpkgs, which has a binary cache.
{
  pkgs,
  bend,
  bendtt,
  leanPkgs,
}:
{
  default = pkgs.stdenvNoCC.mkDerivation {
    name = "telomare";
    nativeBuildInputs = [
      bend
      leanPkgs.glslang
    ];
    # Bend's launcher otherwise checks for a newer release on every run.
    # (Under structured attributes only `env` reaches the environment.)
    env.BEND_NO_TELEMETRY = "1";
    env.BENDTT = "${bendtt}/bin/bendtt";
    env.CPATH = "${leanPkgs.vulkan-headers}/include";
    env.TELOMARE_VULKAN = "${leanPkgs.vulkan-loader}/lib/libvulkan.so.1";
    # corepkgs builds with structured attributes, which leave `name` an
    # unexported shell variable: direnv drops it, and prompts that show the
    # environment's name (any-nix-shell's reads `$name`) have none.
    shellHook = ''
      export name
    '';
    phases = [ "buildPhase" ];
    buildPhase = ''
      echo "This derivation is not meant to be built, only to be used with nix develop"
      touch $out
    '';
  };
}
