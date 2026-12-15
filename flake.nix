{
  description = "Python data science, optimization, and ML development environment";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs = { self, nixpkgs }:
    let
      supportedSystems = [ "x86_64-linux" "aarch64-linux" "x86_64-darwin" "aarch64-darwin" ];
      forEachSupportedSystem = f: nixpkgs.lib.genAttrs supportedSystems (system: f {
        pkgs = import nixpkgs { inherit system; };
      });
    in
    {
      devShells = forEachSupportedSystem ({ pkgs }: {
        default = pkgs.mkShell {
          buildInputs = with pkgs; [
            python3          # venv + ensurepip come with this
            graphviz
            stdenv.cc.cc.lib
            zlib
          ];

          shellHook = ''
            export LD_LIBRARY_PATH="${pkgs.stdenv.cc.cc.lib}/lib:${pkgs.zlib}/lib:$LD_LIBRARY_PATH"

            # Nix-provided site-packages must not leak into the venv
            unset PYTHONPATH

            if [ ! -d .venv ]; then
              echo "Creating Python virtual environment..."
              python3 -m venv .venv
            fi
            source .venv/bin/activate

            # Only reinstall when this flake file changes
            stamp=.venv/.deps-stamp
            if [ ! -f "$stamp" ] || [ flake.nix -nt "$stamp" ]; then
              python -m pip install --upgrade pip && \
              python -m pip install \
                cvxopt graphviz ipython ipythonblocks ipywidgets jupyter keras \
                matplotlib networkx numpy opencv-contrib-python pandas pillow \
                pytest pytest-cov qpsolvers scipy sortedcontainers tensorflow \
                scikit-learn \
              && touch "$stamp" \
              && echo "🚀 Python environment is ready!" \
              || echo "⚠️  pip install failed"
            fi
          '';
        };
      });
    };
}
