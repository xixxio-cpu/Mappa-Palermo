# Mappa t-SNE · Arredo urbano di Palermo

Una mappa t-SNE di 162 fotografie del centro storico di Palermo: lampioni, chiusini, grate, cancellate, fontanelle e chioschi.
Ogni foto è un punto, e le foto che si somigliano finiscono vicine.
La pagina si apre in **3D**: la nuvola gira da sola e si ruota trascinando. Il pulsante con il cubo passa alla mappa **2D**.
Sullo sfondo girano i modelli 3D in wireframe degli oggetti dell'archivio: lampione, lampione a mensola, candelabro, chiusino, grata, fontanella, chiosco, dissuasori, cancellata.
La pagina ha la stessa grafica della *Mappa storica di Palermo*.

```
IMMAGINI → EMBEDDING NUMERICI → t-SNE → MAPPA VISIVA → INTERPRETAZIONE CRITICA
```

## Struttura

| Cartella / file | Contenuto |
|---|---|
| `01_immagini/` | le 162 foto, `IMG_0001.jpg` … `IMG_0162.jpg` (lato lungo 1024 px) |
| `02_database/database_immagini.csv` | il database: una riga per foto, nello stesso ordine dei punti |
| `05_mappa/tsne.json` | il risultato letto dalla pagina (coordinate, dati della foto, immagini più simili) |
| `05_mappa/tsne_coordinate.csv` | `id, filename, x, y`: le coordinate t-SNE 2D da consegnare |
| `05_mappa/tsne_coordinate_3d.csv` | `id, filename, x, y, z`: le coordinate t-SNE 3D |
| `05_mappa/embedding.csv` | il vettore numerico di ogni immagine |
| `miniature/` | miniature quadrate usate come punti della mappa |
| `script/tsne.py` | lo script che calcola embedding e t-SNE |
| `.github/workflows/tsne.yml` | fa partire lo script su GitHub (Actions) |
| `index.html` | la pagina della mappa t-SNE |
| `mappa-storica.html` | la Mappa storica di Palermo (epoche 1800 / 1900 / 2026), aperta dal pulsante «Mappa storica» |

## Come funziona

1. **Embedding.** GitHub Actions apre ogni foto con il modello **CLIP ViT-B/32**, che la trasforma in un vettore di 512 numeri. Il vettore descrive il contenuto visivo della foto.
2. **t-SNE.** I 162 vettori vengono ridotti due volte: a 2 dimensioni per la mappa piana e a 3 per la vista 3D, con perplessità 30 e seme fisso 42. Così la mappa resta uguale a ogni calcolo.
3. **Immagini più simili.** Per ogni foto vengono salvate le 6 foto più vicine nello spazio degli embedding. Questa vicinanza è più affidabile della distanza sulla mappa.
4. **Mappa.** `index.html` legge `05_mappa/tsne.json` e mostra le foto. Il colore dell'anello indica la categoria del database.

## Scheda della foto

Cliccando una foto, il suo pallino si ingrandisce e si trasforma in metà pagina con la foto grande, che sfuma verso destra (sul telefono verso il basso).
Accanto compare il **modello 3D in wireframe** del tipo di oggetto. Ci sono 14 modelli, uno per categoria.
Il modello gira da solo a 360°: si può trascinare, lanciare e ingrandire con la rotella, e al rilascio torna in posizione e continua a girare.
Sotto la foto ci sono i dati del database, le 6 immagini più simili e i link alla foto intera e al punto di scatto.
Chiudendo, la foto torna a essere il pallino sulla mappa.

Con le **frecce ‹ ›** sulla foto, i tasti **← →** o scorrendo col dito si passa alla foto precedente o successiva **della stessa categoria**. Il contatore in alto a sinistra mostra a che punto sei, es. «Lampione su palo 3 / 32».
Il passaggio è animato:
1. la foto torna nel suo pallino;
2. sulla mappa restano accese solo le foto della categoria e una linea tratteggiata, con una testa luminosa, viaggia dalla foto di partenza a quella di arrivo, mentre la vista ruota (3D) o si sposta (2D) verso di essa;
3. il pallino di arrivo si allarga nella nuova scheda.

## Comandi della pagina

| Azione | 3D | 2D |
|---|---|---|
| Trascinare | ruota la nuvola | sposta la mappa |
| Rotella, + −, due dita | zoom | zoom |
| Clic su una foto | il pallino si allarga fino a metà pagina: foto grande e, accanto, il modello 3D dell'oggetto | idem |
| Spazio o pulsante ‖ | ferma o riavvia la rotazione | — |
| Frecce | ruotano la nuvola | — |
| Tasto 3 o pulsante cubo | passa al 2D | passa al 3D |
| / | cerca | cerca |

La nuvola non si ferma mai: quando la lasci dopo averla girata, continua con lo slancio del gesto, che sfuma nella rotazione automatica. L'inclinazione torna da sola alla posizione base.
Con una scheda aperta la foto scelta resta davanti. Quando chiudi la scheda, la nuvola riprende subito a girare.
Gli indirizzi `…/#2d` e `…/#3d` aprono direttamente una delle due viste.

Il calcolo riparte da solo ogni volta che cambiano le foto, il database o lo script.
Per avviarlo a mano: scheda **Actions** → **Calcola mappa t-SNE** → **Run workflow**.

> La prima versione di `05_mappa/` è **provvisoria**: è calcolata solo su colori e contorni, e la pagina lo segnala con l'etichetta "provvisoria".
> Quando Actions finisce (circa 3–5 minuti) la sostituisce con la versione CLIP.

## Pubblicare la pagina (GitHub Pages)

1. **Settings** → **Pages**.
2. In *Build and deployment* scegli **Deploy from a branch**, branch **main**, cartella **/ (root)**, poi **Save**.
3. Dopo un minuto la mappa è online su `https://xixxio-cpu.github.io/Mappa-Palermo/`.
   La mappa storica è su `https://xixxio-cpu.github.io/Mappa-Palermo/mappa-storica.html`.

Per aggiornare la mappa storica, carica la nuova versione con lo stesso nome `mappa-storica.html` (Add file → Upload files).

Aperta con doppio clic dal computer, la pagina non funziona, perché il browser blocca la lettura dei dati.
Va aperta dall'indirizzo di GitHub Pages.

## Aggiungere o cambiare foto

1. Metti la foto in `01_immagini/` con il nome successivo (es. `IMG_0163.jpg`).
2. Aggiungi la riga in `02_database/database_immagini.csv`.
3. Aggiungi la miniatura in `miniature/`, con lo stesso nome, quadrata, circa 160 px.
4. Fai il commit: Actions ricalcola tutto.

Lo script si ferma con un messaggio chiaro se un file del database manca nella cartella o se un `id` è ripetuto.

## Limiti

- t-SNE conserva soprattutto le **vicinanze locali**: le distanze tra gruppi lontani non vanno lette come misure.
- I gruppi sono ipotesi da verificare tornando alle foto, non una classificazione automatica.
- CLIP è un modello generale, addestrato su immagini del web. Raggruppa per soggetto e inquadratura più che per epoca o stile.
- Le categorie, i soggetti e le note nel database sono descrizioni da rileggere e correggere.

Contatti: Francesco Paolo Vitale · Riccardo Mulinelli
