# Arrête le script en cas d'erreur PowerShell
$ErrorActionPreference = "Stop"

# Fonction utilitaire pour exécuter une commande et vérifier son code de retour
function Invoke-Step {
    param (
        [string]$StepName,
        [scriptblock]$Command
    )
    Write-Host "`n=== $StepName ===" -ForegroundColor Cyan
    & $Command
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Erreur lors de l'etape '$StepName' (Code de sortie : $LASTEXITCODE)." -ForegroundColor Red
        exit $LASTEXITCODE
    }
}

# Exécution séquentielle des 3 commandes
Invoke-Step "1. Entrainement du modele" {
    python .\logreg_train.py .\datas\dataset_train.csv
}

Invoke-Step "2. Prediction sur les donnees de test" {
    python .\logreg_predict.py .\datas\dataset_test.csv weights.pkl
}

Invoke-Step "3. Evaluation des resultats" {
    python .\evaluate.py .\verite.csv .\houses.csv
}

Write-Host "`nPipeline termine avec succes !" -ForegroundColor Green
