package fr.accordeonscan

import android.content.Context
import android.content.Intent
import android.graphics.pdf.PdfDocument
import android.net.Uri
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.drawIntoCanvas
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.FileProvider
import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import androidx.lifecycle.viewmodel.compose.viewModel
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

class VM : ViewModel() {
    var busy by mutableStateOf(false); private set
    var error by mutableStateOf<String?>(null); private set
    var score by mutableStateOf<Score?>(null); private set
    var needModels by mutableStateOf(false); private set
    var status by mutableStateOf(""); private set
    var percent by mutableStateOf(0); private set
    private var pending: Triple<Context, Uri, Options>? = null

    fun run(ctx: Context, uri: Uri, opt: Options) {
        if (busy) return
        val app = ctx.applicationContext
        pending = Triple(app, uri, opt)
        busy = true; error = null; score = null; needModels = false; status = "Lecture de la partition…"; percent = 0
        viewModelScope.launch {
            val poll = launch(Dispatchers.Default) {
                while (true) { delay(800); Engine.status(app)?.let { if (it.label.isNotEmpty()) status = it.label; percent = it.percent } }
            }
            try { score = withContext(Dispatchers.Default) { Engine.convert(app, uri, opt) } }
            catch (e: NeedModels) { needModels = true }
            catch (e: ConvertError) { error = e.message }
            catch (e: Throwable) { error = "Erreur inattendue : ${e.javaClass.simpleName} ${e.message ?: ""}" }
            finally { poll.cancel(); busy = false }
        }
    }

    /** Telecharge les modeles de lecture (une seule fois) puis relance la lecture en attente. */
    fun downloadModels() {
        val (app, uri, opt) = pending ?: return
        if (busy) return
        busy = true; error = null; status = "Téléchargement des modèles…"; percent = 0
        viewModelScope.launch {
            val poll = launch(Dispatchers.Default) { while (true) { delay(500); Engine.status(app)?.let { percent = it.download } } }
            val err = try { withContext(Dispatchers.IO) { Engine.downloadModels(app) } } catch (e: Throwable) { e.message ?: "Téléchargement impossible" }
            poll.cancel(); busy = false
            if (err == null) { needModels = false; run(app, uri, opt) } else error = err
        }
    }
}

class MainActivity : ComponentActivity() {
    private var shared by mutableStateOf<Uri?>(null)
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        shared = sharedUri(intent)
        setContent { MaterialTheme { Screen(shared) { shared = null } } }
    }
    override fun onNewIntent(intent: Intent) { super.onNewIntent(intent); shared = sharedUri(intent) }
    @Suppress("DEPRECATION")
    private fun sharedUri(i: Intent?): Uri? = if (i?.action == Intent.ACTION_SEND) i.getParcelableExtra(Intent.EXTRA_STREAM) else null
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun Screen(sharedUri: Uri?, consumeShared: () -> Unit, vm: VM = viewModel()) {
    val ctx = LocalContext.current
    var clavier by remember { mutableStateOf("auto") }
    var mesure by remember { mutableStateOf("") }
    var transpose by remember { mutableStateOf("") }
    var showTab by remember { mutableStateOf(false) }
    var lastUri by remember { mutableStateOf<Uri?>(null) }

    fun go(u: Uri) { lastUri = u; vm.run(ctx, u, Options(clavier, mesure.trim(), transpose.trim())) }
    val pick = rememberLauncherForActivityResult(ActivityResultContracts.GetContent()) { u -> if (u != null) go(u) }
    var camUri by remember { mutableStateOf<Uri?>(null) }
    val takePhoto = rememberLauncherForActivityResult(ActivityResultContracts.TakePicture()) { ok -> if (ok) camUri?.let { go(it) } }
    LaunchedEffect(sharedUri) { sharedUri?.let { go(it); consumeShared() } }

    Scaffold(topBar = { TopAppBar(title = { Text("Accordéon Scan") }) }) { pad ->
        Column(Modifier.padding(pad).padding(14.dp).verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(10.dp)) {
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                Button(enabled = !vm.busy, onClick = {
                    val f = File(ctx.cacheDir, "photo_${System.currentTimeMillis()}.jpg")
                    val u = FileProvider.getUriForFile(ctx, "${ctx.packageName}.files", f)
                    camUri = u; takePhoto.launch(u)
                }) { Text("Photographier") }
                OutlinedButton(enabled = !vm.busy, onClick = { pick.launch("*/*") }) { Text("Photo, PDF ou MusicXML") }
            }
            Text("Posez la partition bien à plat, de face, bien éclairée, une page à la fois.", fontSize = 12.sp)
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                listOf("auto", "2", "3").forEach { v -> FilterChip(clavier == v, { clavier = v }, label = { Text(if (v == "auto") "Clavier auto" else "$v rangs") }) }
            }
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                OutlinedTextField(mesure, { mesure = it }, label = { Text("Mesure (ex. 3/4)") }, singleLine = true, modifier = Modifier.weight(1f))
                OutlinedTextField(transpose, { transpose = it }, label = { Text("Transp. (auto, -2…)") }, singleLine = true, modifier = Modifier.weight(1f))
            }
            lastUri?.let { u -> if (!vm.busy) OutlinedButton(onClick = { go(u) }) { Text("Relancer avec ces réglages") } }

            if (vm.busy) {
                if (vm.percent in 1..99) LinearProgressIndicator(progress = { vm.percent / 100f }, modifier = Modifier.fillMaxWidth())
                else LinearProgressIndicator(Modifier.fillMaxWidth())
                Text("${vm.status} ${if (vm.percent in 1..99) "(${vm.percent} %)" else ""}", fontSize = 12.sp)
                Text("Tout est calculé sur le téléphone : de 20 secondes à quelques minutes par page. Laissez l'application ouverte.", fontSize = 12.sp)
            }
            if (vm.needModels && !vm.busy) {
                Text("Lire une photo ou un scan demande les modèles de reconnaissance (61 Mo). Téléchargement unique, ensuite l'application fonctionne sans connexion.")
                Button(onClick = { vm.downloadModels() }) { Text("Télécharger les modèles (61 Mo)") }
            }
            vm.error?.let { Text(it, color = MaterialTheme.colorScheme.error) }

            vm.score?.let { sc ->
                val renderer = remember(sc) { TabRenderer(sc, 400f, Float.MAX_VALUE) }
                BoxWithConstraints(Modifier.fillMaxWidth().background(Color.White)) {
                    val widthPx = with(LocalDensity.current) { maxWidth.toPx() }
                    val scale = widthPx / 400f
                    val h = with(LocalDensity.current) { (renderer.contentHeight * scale).toDp() }
                    Canvas(Modifier.fillMaxWidth().height(h)) {
                        drawIntoCanvas { c -> c.nativeCanvas.save(); c.nativeCanvas.scale(scale, scale); renderer.drawPage(c.nativeCanvas, 0); c.nativeCanvas.restore() }
                    }
                }
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    Button(onClick = { sharePdf(ctx, sc) }) { Text("Partager en PDF") }
                    OutlinedButton(onClick = { showTab = !showTab }) { Text(if (showTab) "Masquer le texte" else "Texte de la tablature") }
                }
                if (sc.unreliable.isNotBlank()) Text("⚠ ${sc.unreliable}", color = MaterialTheme.colorScheme.error)
                if (showTab) SelectionContainer { Text(sc.tabText, fontFamily = FontFamily.Monospace, fontSize = 12.sp, modifier = Modifier.horizontalScroll(rememberScrollState())) }
                Text("À vérifier", style = MaterialTheme.typography.titleSmall)
                sc.notes.forEach { Text("• $it", fontSize = 12.sp) }
            }
        }
    }
}

private fun sharePdf(ctx: Context, sc: Score) {
    val r = TabRenderer(sc, 595f, 842f)
    val doc = PdfDocument()
    for (p in 0 until r.pageCount) {
        val page = doc.startPage(PdfDocument.PageInfo.Builder(595, 842, p + 1).create())
        r.drawPage(page.canvas, p)
        doc.finishPage(page)
    }
    val f = File(ctx.cacheDir, "tablature.pdf")
    f.outputStream().use { doc.writeTo(it) }
    doc.close()
    val u = FileProvider.getUriForFile(ctx, "${ctx.packageName}.files", f)
    ctx.startActivity(Intent.createChooser(Intent(Intent.ACTION_SEND).apply {
        type = "application/pdf"; putExtra(Intent.EXTRA_STREAM, u); addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
    }, "Partager la tablature"))
}
