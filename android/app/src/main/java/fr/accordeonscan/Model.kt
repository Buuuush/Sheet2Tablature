package fr.accordeonscan

import org.json.JSONObject

class ConvertError(message: String) : Exception(message)
class NeedModels : Exception("Modèles de lecture absents")

data class Btn(val num: Int, val rank: Int, val push: Boolean)
data class RhItem(val dur: Double, val rest: Boolean, val grace: Boolean, val tie: Boolean, val tuplet: Pair<Int, Int>?, val btns: List<Btn>) {
    /** duree reelle (triolets pris en compte, ornements nuls), en noires */
    val sounding: Double get() = if (grace) 0.0 else if (tuplet != null) dur * tuplet.second / tuplet.first else dur
}
data class LhEl(val dur: Double, val kind: String, val label: String, val push: Boolean)
data class Meas(val number: Int, val repeatStart: Boolean, val repeatEnd: Int, val volta: List<Int>, val length: Double,
                val rh: List<RhItem>, val lh: List<LhEl>)
data class Score(val title: String, val composer: String, val keyboard: String, val timeSig: String, val tempo: String,
                 val notes: List<String>, val unreliable: String, val tabText: String, val measures: List<Meas>)

fun parseScore(json: String): Score {
    val o = JSONObject(json)
    if (!o.getBoolean("ok")) {
        if (o.optBoolean("need_models")) throw NeedModels()
        throw ConvertError(o.optString("error", "Conversion échouée"))
    }
    fun strings(k: String) = o.getJSONArray(k).let { a -> List(a.length()) { a.getString(it) } }
    val ms = o.getJSONArray("measures").let { a ->
        List(a.length()) { i ->
            val m = a.getJSONObject(i)
            val rh = m.getJSONArray("rh").let { r ->
                List(r.length()) { j ->
                    val x = r.getJSONObject(j)
                    val b = x.getJSONArray("b")
                    val tp = x.optJSONArray("tp")
                    RhItem(x.getDouble("d"), x.getBoolean("r"), x.getBoolean("g"), x.getBoolean("tie"),
                        if (tp != null && tp.length() == 2) tp.getInt(0) to tp.getInt(1) else null,
                        List(b.length()) { k -> b.getJSONObject(k).let { Btn(it.getInt("n"), it.getInt("k"), it.getString("s") == "p") } })
                }
            }
            val lh = m.getJSONArray("lh").let { r ->
                List(r.length()) { j -> r.getJSONObject(j).let { LhEl(it.getDouble("d"), it.getString("t"), it.getString("l"), it.getString("s") == "p") } }
            }
            val v = m.getJSONArray("volta")
            Meas(m.getInt("n"), m.getBoolean("rs"), m.getInt("re"), List(v.length()) { v.getInt(it) }, m.getDouble("len"), rh, lh)
        }
    }
    return Score(o.optString("title"), o.optString("composer"), o.optString("keyboard"), o.optString("time_sig"),
        o.optString("tempo"), strings("notes"), o.optString("unreliable"), o.optString("tab_text"), ms)
}
