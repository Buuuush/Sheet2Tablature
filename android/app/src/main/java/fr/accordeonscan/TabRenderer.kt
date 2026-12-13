package fr.accordeonscan

import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.graphics.Typeface
import kotlin.math.max
import kotlin.math.min

/**
 * Dessine la tablature (remplace LilyPond). Meme dessin pour l'ecran (une seule longue page) et pour le PDF (pages A4).
 * Main droite : ligne du haut = pousse (rond plein), ligne du bas = tire (rond vide) ; ' et '' = 2e et 3e rang.
 * Sous la portee : rythme (tige + crochets). Tout en bas : basses (majuscule) et accords (minuscule), souligne = tire.
 */
class TabRenderer(private val s: Score, private val pageW: Float, private val pageH: Float) {
    private class Sys(val ms: List<Meas>, val widths: List<Float>)

    private val margin = 16f
    private val sysH = 112f
    private val headerH = 74f
    private val systems = ArrayList<Pair<Int, Sys>>()      // (page, systeme)
    private val ys = ArrayList<Float>()
    var pageCount = 1; private set
    var contentHeight = 0f; private set

    init {
        val avail = pageW - 2 * margin
        fun nat(m: Meas) = max(76f, 24f * max(m.rh.size, 1) + 30f) + (if (m.repeatStart) 8f else 0f) + (if (m.repeatEnd > 0) 8f else 0f)
        var line = ArrayList<Meas>(); var sum = 0f
        val lines = ArrayList<List<Meas>>()
        for (m in s.measures) {
            val w = nat(m)
            if (line.isNotEmpty() && sum + w > avail) { lines.add(line); line = ArrayList(); sum = 0f }
            line.add(m); sum += w
        }
        if (line.isNotEmpty()) lines.add(line)
        var page = 0; var y = margin + headerH
        for (ln in lines) {
            if (y + sysH > pageH - margin && y > margin + headerH) { page++; y = margin }
            val nw = ln.map(::nat); val tot = nw.sum()
            val k = if (tot >= 0.55f * avail) avail / tot else 1f
            systems.add(page to Sys(ln, nw.map { it * k })); ys.add(y)
            y += sysH
        }
        pageCount = page + 1
        contentHeight = y + margin
    }

    // ------------------------------------------------------------------------------------------ peinture
    private fun paint(size: Float = 11f, bold: Boolean = false, align: Paint.Align = Paint.Align.CENTER, color: Int = Color.BLACK,
                      style: Paint.Style = Paint.Style.FILL, stroke: Float = 1f, italic: Boolean = false) = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        this.color = color; textSize = size; textAlign = align; this.style = style; strokeWidth = stroke
        typeface = Typeface.create(Typeface.SANS_SERIF, if (bold && italic) Typeface.BOLD_ITALIC else if (bold) Typeface.BOLD else if (italic) Typeface.ITALIC else Typeface.NORMAL)
    }

    fun drawPage(c: Canvas, page: Int) {
        c.drawColor(Color.WHITE)
        if (page == 0) drawHeader(c)
        for ((i, p) in systems.withIndex()) if (p.first == page) drawSystem(c, p.second, ys[i])
    }

    private fun drawHeader(c: Canvas) {
        val cx = pageW / 2
        c.drawText(s.title.ifBlank { "Tablature" }, cx, margin + 20f, paint(20f, bold = true))
        if (s.composer.isNotBlank()) c.drawText(s.composer, pageW - margin, margin + 36f, paint(10f, align = Paint.Align.RIGHT, italic = true))
        val tempo = s.tempo.let { if (it.startsWith("4=")) "♩ = " + it.substring(2) else it }
        c.drawText("${s.keyboard} · ${s.timeSig} · $tempo", margin, margin + 36f, paint(9.5f, align = Paint.Align.LEFT, color = 0xFF555555.toInt()))
        c.drawText("Ligne haute = poussé (rond plein) · ligne basse = tiré (rond vide) · ' et '' = 2e et 3e rang",
            margin, margin + 50f, paint(8f, align = Paint.Align.LEFT, color = 0xFF555555.toInt()))
        c.drawText("Basses : majuscule = basse, minuscule = accord · lettre soulignée = tiré",
            margin, margin + 61f, paint(8f, align = Paint.Align.LEFT, color = 0xFF555555.toInt()))
    }

    private fun drawSystem(c: Canvas, sys: Sys, y0: Float) {
        val yT = y0 + 30f; val yB = y0 + 52f; val yBass = y0 + 98f
        val line = paint(style = Paint.Style.STROKE, stroke = 0.9f)
        val thick = paint(style = Paint.Style.STROKE, stroke = 3f)
        var x = margin
        for ((idx, m) in sys.ms.withIndex()) {
            val w = sys.widths[idx]
            c.drawLine(x, yT, x + w, yT, line); c.drawLine(x, yB, x + w, yB, line)
            // barres
            c.drawLine(x, yT, x, yB, line)
            if (m.repeatStart) { c.drawLine(x + 3f, yT, x + 3f, yB, thick); c.drawLine(x + 8f, yT, x + 8f, yB, line); repeatDots(c, x + 13f, yT, yB) }
            val last = idx == sys.ms.size - 1 && m === s.measures.last()
            when {
                m.repeatEnd > 0 -> { repeatDots(c, x + w - 13f, yT, yB); c.drawLine(x + w - 8f, yT, x + w - 8f, yB, line); c.drawLine(x + w - 3f, yT, x + w - 3f, yB, thick) }
                last -> { c.drawLine(x + w - 6f, yT, x + w - 6f, yB, line); c.drawLine(x + w - 2f, yT, x + w - 2f, yB, thick) }
                else -> c.drawLine(x + w, yT, x + w, yB, line)
            }
            c.drawText(m.number.toString(), x + 3f, yT - 8f, paint(7.5f, align = Paint.Align.LEFT, color = 0xFF777777.toInt()))
            if (m.volta.isNotEmpty()) {
                val first = idx == 0 || sys.ms[idx - 1].volta != m.volta
                c.drawLine(x + 2f, yT - 16f, x + w - 2f, yT - 16f, line)
                if (first) { c.drawLine(x + 2f, yT - 16f, x + 2f, yT - 8f, line); c.drawText(m.volta.joinToString(",") + ".", x + 6f, yT - 18f, paint(8f, align = Paint.Align.LEFT)) }
            }
            drawMeasure(c, m, x, w, yT, yB, yBass)
            x += w
        }
    }

    private fun repeatDots(c: Canvas, x: Float, yT: Float, yB: Float) {
        val p = paint()
        val mid = (yT + yB) / 2
        c.drawCircle(x, mid - 4.5f, 1.6f, p); c.drawCircle(x, mid + 4.5f, 1.6f, p)
    }

    private fun drawMeasure(c: Canvas, m: Meas, x: Float, w: Float, yT: Float, yB: Float, yBass: Float) {
        val left = x + 14f + (if (m.repeatStart) 12f else 0f)
        val right = x + w - 12f - (if (m.repeatEnd > 0) 12f else 0f)
        val items = m.rh
        // positions horizontales : poids croissant avec la duree reelle
        val wt = items.map { if (it.grace) 0.45 else 0.8 + 0.5 * min(it.sounding, 2.0) }
        val total = max(wt.sum(), 0.001)
        val xs = ArrayList<Float>(); val ts = ArrayList<Double>()
        var cum = 0.0; var t = 0.0
        for ((i, it) in items.withIndex()) { xs.add(left + ((cum + wt[i] / 2) / total * (right - left)).toFloat()); ts.add(t); cum += wt[i]; t += it.sounding }

        fun xAt(time: Double): Float {
            if (items.isEmpty()) return left + (time / max(m.length, 0.25) * (right - left)).toFloat()
            var i = ts.indexOfLast { it <= time + 1e-6 }.coerceAtLeast(0)
            val nextT = if (i + 1 < ts.size) ts[i + 1] else m.length.coerceAtLeast(ts[i] + 0.25)
            val nextX = if (i + 1 < xs.size) xs[i + 1] else right - 6f
            val f = ((time - ts[i]) / max(nextT - ts[i], 0.25)).coerceIn(0.0, 1.0)
            return xs[i] + (nextX - xs[i]) * f.toFloat()
        }

        for ((i, it) in items.withIndex()) {
            val cx = xs[i]
            val small = it.grace
            if (it.rest || it.btns.isEmpty()) {
                c.drawRect(cx - 5f, (yT + yB) / 2 - 2.5f, cx + 5f, (yT + yB) / 2 + 2.5f, paint())
            } else {
                val push = it.btns[0].push
                val cy = if (push) yT else yB
                val r = if (small) 6f else 9f
                val label = it.btns.joinToString("+") { b -> b.num.toString() }
                val tp = paint(if (small) 8f else 11f, bold = true, color = if (push) Color.WHITE else Color.BLACK)
                val wRect = if (it.btns.size > 1) max(r, tp.measureText(label) / 2 + 4f) else r
                val fill = paint(style = Paint.Style.FILL, color = if (push) Color.BLACK else Color.WHITE)
                c.drawRoundRect(cx - wRect, cy - r, cx + wRect, cy + r, r, r, fill)
                c.drawRoundRect(cx - wRect, cy - r, cx + wRect, cy + r, r, r, paint(style = Paint.Style.STROKE, stroke = 1.1f))
                c.drawText(label, cx, cy + tp.textSize * 0.36f, tp)
                val rank = it.btns.maxOf { b -> b.rank }
                if (rank > 1) c.drawText("'".repeat(rank - 1), cx + wRect + 1f, cy - r + 6f, paint(11f, bold = true, align = Paint.Align.LEFT))
            }
            if (it.tie) {
                val nx = if (i + 1 < xs.size) xs[i + 1] else right
                val p = Path().apply { moveTo(cx + 8f, yB + 8f); quadTo((cx + nx) / 2, yB + 17f, nx - 8f, yB + 8f) }
                c.drawPath(p, paint(style = Paint.Style.STROKE, stroke = 0.9f))
            }
            if (!it.grace) drawRhythm(c, cx, yB + 28f, it.dur)
            if (it.tuplet != null && (i == 0 || items[i - 1].tuplet != it.tuplet))
                c.drawText(it.tuplet.first.toString(), cx + 10f, yB + 38f, paint(8f, italic = true))
        }

        var lt = 0.0
        for (e in m.lh) {
            if (e.kind != "r" && e.label.isNotBlank()) {
                val lx = xAt(lt)
                val p = paint(13f, bold = true)
                c.drawText(e.label, lx, yBass, p)
                if (!e.push) { val hw = p.measureText(e.label) / 2; c.drawLine(lx - hw, yBass + 2.5f, lx + hw, yBass + 2.5f, paint(style = Paint.Style.STROKE, stroke = 1.3f)) }
            }
            lt += e.dur
        }
    }

    /** Tige + crochets sous la portee (pas de ligature : lisible en petit). */
    private fun drawRhythm(c: Canvas, x: Float, yHead: Float, dur: Double) {
        val dotted = listOf(6.0, 3.0, 1.5, 0.75, 0.375).any { kotlin.math.abs(dur - it) < 1e-6 }
        val base = if (dotted) dur / 1.5 else dur
        val hollow = base >= 2.0 - 1e-6
        val p = paint(style = if (hollow) Paint.Style.STROKE else Paint.Style.FILL, stroke = 1f)
        c.drawOval(x - 3.2f, yHead - 2.4f, x + 3.2f, yHead + 2.4f, p)
        if (base < 4.0 - 1e-6) {
            val top = yHead - 15f
            val l = paint(style = Paint.Style.STROKE, stroke = 1f)
            c.drawLine(x + 3f, yHead, x + 3f, top, l)
            val flags = when { base <= 0.125 + 1e-6 -> 3; base <= 0.25 + 1e-6 -> 2; base <= 0.5 + 1e-6 -> 1; else -> 0 }
            for (f in 0 until flags) c.drawLine(x + 3f, top + 3.2f * f, x + 8f, top + 3.2f * f + 4f, paint(style = Paint.Style.STROKE, stroke = 1.2f))
        }
        if (dotted) c.drawCircle(x + 7f, yHead + 0.5f, 1.1f, paint())
    }
}
