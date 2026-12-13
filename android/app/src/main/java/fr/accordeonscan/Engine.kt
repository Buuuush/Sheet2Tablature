package fr.accordeonscan

import android.content.Context
import android.net.Uri
import android.provider.OpenableColumns
import com.chaquo.python.Python
import com.chaquo.python.android.AndroidPlatform
import com.chaquo.python.PyObject
import org.json.JSONObject
import java.io.File

data class Options(val clavier: String = "auto", val mesure: String = "", val transpose: String = "", val basses: String = "motif")

/** Appelle le coeur Python (accordeon_tab, embarque dans l'APK) : tout se passe sur le telephone, sans reseau. */
object Engine {
    fun convert(ctx: Context, uri: Uri, opt: Options): Score {
        val work = File(ctx.cacheDir, "job").apply { deleteRecursively(); mkdirs() }
        val src = copyInput(ctx, uri, work)
        val json = module(ctx)
            .callAttr("convert_file", src.path, File(work, "out").path, opt.clavier, opt.mesure, opt.transpose, opt.basses, "")
            .toString()
        return parseScore(json)
    }

    private var ready = false

    @Synchronized
    private fun module(ctx: Context): PyObject {
        if (!Python.isStarted()) Python.start(AndroidPlatform(ctx.applicationContext))
        val m = Python.getInstance().getModule("mobile_entry")
        if (!ready) { m.callAttr("setup", ctx.filesDir.path); ready = true }
        return m
    }

    /** Telecharge les modeles de lecture (une fois). Retourne null si tout va bien, sinon le message d'erreur. */
    fun downloadModels(ctx: Context): String? = module(ctx).callAttr("download_models").toString().takeIf { it != "ok" }

    data class Status(val label: String, val percent: Int, val download: Int)

    fun status(ctx: Context): Status? = try {
        val o = JSONObject(module(ctx).callAttr("progress").toString())
        val label = when (o.optString("state")) {
            "Segmenting" -> "Lecture des symboles…"
            "Extracting" -> "Détection des portées…"
            "Transforming" -> "Reconnaissance des notes…"
            else -> ""
        }
        Status(label, o.optInt("percent"), o.optInt("download"))
    } catch (e: Exception) { null }

    private fun copyInput(ctx: Context, uri: Uri, dir: File): File {
        val name = ctx.contentResolver.query(uri, null, null, null, null)?.use { c ->
            if (c.moveToFirst()) c.getColumnIndex(OpenableColumns.DISPLAY_NAME).takeIf { it >= 0 }?.let(c::getString) else null
        }.orEmpty()
        val bytes = ctx.contentResolver.openInputStream(uri)?.use { it.readBytes() } ?: throw ConvertError("Fichier illisible")
        if (bytes.isEmpty()) throw ConvertError("Fichier vide")
        // l'extension decide du lecteur Python : on la deduit du contenu quand le nom n'est pas fiable
        val ext = when {
            bytes.size > 4 && bytes[0] == '%'.code.toByte() && bytes[1] == 'P'.code.toByte() && bytes[2] == 'D'.code.toByte() -> "pdf"
            bytes.size > 2 && bytes[0] == 'P'.code.toByte() && bytes[1] == 'K'.code.toByte() -> "mxl"
            bytes.size > 3 && bytes[0] == 0x89.toByte() && bytes[1] == 'P'.code.toByte() -> "png"
            bytes.size > 3 && bytes[0] == 0xFF.toByte() && bytes[1] == 0xD8.toByte() -> "jpg"
            name.substringAfterLast('.', "").lowercase() in setOf("musicxml", "xml") -> "musicxml"
            else -> "musicxml"
        }
        return File(dir, "partition.$ext").also { it.writeBytes(bytes) }
    }
}
