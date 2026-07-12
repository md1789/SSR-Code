param(
  [int]$Trials = 6,
  [string]$Config = "configs/json_repair_pilot.yaml",
  [string]$OutputPrefix = "outputs/json_repair_pilot_real_trial",
  [string]$CachePrefix = ".cache/json_repair_pilot_real_trial",
  [string]$ModelProvider = "openai_compatible",
  [string]$Model = $env:OPENAI_MODEL,
  [string]$AggregateOutput = "outputs/json_repair_pilot_real_aggregate.json"
)

$ErrorActionPreference = "Stop"

if (-not $env:OPENAI_API_KEY) {
  throw "OPENAI_API_KEY is not set."
}
if (-not $env:OPENAI_BASE_URL) {
  $env:OPENAI_BASE_URL = "https://api.openai.com/v1"
}
if (-not $Model) {
  throw "OPENAI_MODEL is not set and -Model was not provided."
}

for ($trial = 1; $trial -le $Trials; $trial++) {
  $outputDir = "${OutputPrefix}_${trial}"
  $cacheDir = "${CachePrefix}_${trial}"

  python -m swe_ssr_agent json-repair-pilot `
    --config $Config `
    --sample-size 500 `
    --seed $trial `
    --model-provider $ModelProvider `
    --model $Model `
    --cache-dir $cacheDir `
    --output-dir $outputDir
}

python -m swe_ssr_agent json-repair-aggregate "${OutputPrefix}_*" --output-json $AggregateOutput
