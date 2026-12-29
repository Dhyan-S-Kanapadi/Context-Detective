param(
    [switch]$Focused
)

$ErrorActionPreference = 'Stop'
$container = 'context-detective-3a-test-db-1'
$project = 'context-detective-3a-test'
$network = 'context-detective-3a-test_default'
$image = 'context-detective-3a-test-migrate:latest'
$repository = Split-Path -Parent $PSScriptRoot
$mount = "${repository}:/workspace:ro"
$database = 'context_detective_verify_' + [Guid]::NewGuid().ToString('N').Substring(0, 12)
$created = $false
$exitCode = 1
$previousUrl = [Environment]::GetEnvironmentVariable('POSTGRES_TEST_DATABASE_URL', 'Process')

try {
    $details = docker inspect $container | ConvertFrom-Json
    if ($LASTEXITCODE -ne 0 -or $details[0].Config.Labels.'com.docker.compose.project' -ne $project -or
        $details[0].Config.Labels.'com.docker.compose.service' -ne 'db' -or
        $details[0].State.Health.Status -ne 'healthy') {
        throw 'The expected isolated Compose database is not healthy.'
    }
    $dbUser = docker exec $container printenv POSTGRES_USER
    if ($LASTEXITCODE -ne 0 -or -not $dbUser) { throw 'Could not read test database configuration.' }
    $dbPassword = docker exec $container printenv POSTGRES_PASSWORD
    if ($LASTEXITCODE -ne 0 -or -not $dbPassword) { throw 'Could not read test database configuration.' }
    docker exec $container createdb -U $dbUser $database
    if ($LASTEXITCODE -ne 0) { throw 'Could not create the disposable database.' }
    $created = $true
    $env:POSTGRES_TEST_DATABASE_URL = 'postgresql+psycopg://' + [uri]::EscapeDataString($dbUser) + ':' +
        [uri]::EscapeDataString($dbPassword) + '@db:5432/' + $database
    $migrationCode = @'
import os
from alembic.config import Config
from alembic import command
config = Config('alembic.ini')
config.set_main_option('sqlalchemy.url', os.environ['POSTGRES_TEST_DATABASE_URL'].replace('%', '%%'))
command.heads(config)
command.upgrade(config, 'head')
command.current(config)
'@
    $encoded = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($migrationCode))
    docker run --rm --network $network -e POSTGRES_TEST_DATABASE_URL -v $mount -w /workspace/apps/api $image python -c "import base64; exec(base64.b64decode('$encoded'))"
    if ($LASTEXITCODE -ne 0) { throw 'Fresh-database migration failed.' }
    if ($Focused) {
        $testCommand = 'python -m pip install -q pytest && python -m pytest tests/test_image_search_authorization.py tests/test_worker_configuration.py tests/test_worker_retrieval_postgres.py tests/test_live_image_worker_smoke.py tests/test_web_ingestion_postgres.py -q -p no:cacheprovider'
    } else {
        $testCommand = 'python -m pip install -q ".[dev]" httpx2 && python -m pytest -q -p no:cacheprovider'
    }
    docker run --rm --network $network -e POSTGRES_TEST_DATABASE_URL -v $mount -w /workspace/apps/api $image sh -c $testCommand
    $exitCode = $LASTEXITCODE
} catch {
    Write-Error $_
    $exitCode = 1
} finally {
    [Environment]::SetEnvironmentVariable('POSTGRES_TEST_DATABASE_URL', $previousUrl, 'Process')
    if ($created -and $database -match '^context_detective_verify_[0-9a-f]{12}$') {
        docker exec $container dropdb -U $dbUser $database
        if ($LASTEXITCODE -ne 0) {
            Write-Warning "Could not remove disposable test database $database."
            $exitCode = 1
        }
    }
}
exit $exitCode
