# Mimic

Mimic est un agent d’IA qui lit vos factures et les saisit dans votre logiciel de comptabilité. Montrez-lui une fois comment remplir votre formulaire. Il reproduit ensuite la saisie pour chaque facture et attend votre accord avant de l’enregistrer.

[English README](README.md) · [Guide complet (en anglais)](docs/GUIDE.md)

## Démarrage rapide

Sous **Windows**, ouvrez PowerShell et exécutez :

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://raw.githubusercontent.com/SamyBaouche/mimic/main/install.ps1 | iex"
```

Sous **macOS ou Linux** :

```bash
curl -LsSf https://raw.githubusercontent.com/SamyBaouche/mimic/main/install.sh | sh
```

Le programme d’installation configure uv (avec Python), Mimic et [Ollama](https://ollama.com), puis lance Mimic. Ollama exécute les modèles sur votre ordinateur. Si vous disposez déjà de Python 3.11 ou d’une version plus récente, vous pouvez aussi installer Mimic directement et le lancer :

```sh
pip install mimic-agent
mimic start
```

1. **Montrez votre formulaire à Mimic.** Cliquez sur **+**, collez l’adresse de la page de création d’une facture dans votre logiciel, saisissez et enregistrez une facture comme d’habitude, puis cliquez sur **Finish**. Le formulaire de l’application de démonstration est déjà configuré.
2. **Déposez vos factures.** Vous pouvez utiliser des PDF, des scans, des photos, des fichiers Excel ou CSV, du HTML ou du texte.
3. **Vérifiez la saisie.** Mimic signale les doutes en orange et repère les doublons. Il remplit le formulaire et attend votre confirmation avant d’enregistrer.
4. **Exportez les données.** Choisissez **Download Excel** pour obtenir une ligne par facture ou **Email for approval** pour préparer un brouillon avec le récapitulatif, le total et le fichier Excel en pièce jointe.

Pour relancer Mimic, tapez `mimic start`.
