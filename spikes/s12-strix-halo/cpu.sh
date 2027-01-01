#!/usr/bin/env bash
# Run from a clean repo root. Keep the temporary console project out of the solution.
set -euo pipefail
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
cat > "$tmp/Export.csproj" <<EOF
<Project Sdk="Microsoft.NET.Sdk">
  <PropertyGroup>
    <TargetFramework>net10.0</TargetFramework>
    <OutputType>Exe</OutputType>
    <AllowUnsafeBlocks>true</AllowUnsafeBlocks>
    <Nullable>enable</Nullable>
    <ImplicitUsings>enable</ImplicitUsings>
  </PropertyGroup>
  <ItemGroup>
    <Compile Include="$PWD/spikes/s12-strix-halo/CpuExport.cs" />
    <ProjectReference Include="$PWD/src/Starlings.Roost.Ops/Starlings.Roost.Ops.csproj" />
  </ItemGroup>
</Project>
EOF
dotnet run --project "$tmp/Export.csproj" -c Release -- "$1" "$2"
