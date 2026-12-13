package com.aicelen.andromr;

import java.io.IOException;
import java.io.RandomAccessFile;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.nio.channels.FileChannel;

/** Appels depuis Python (Chaquopy) : les tenseurs passent par des fichiers (voir homr/javabridge.py). */
public final class Bridge {
    private Bridge() {}

    private static FloatBuffer readFloats(String path) throws IOException {
        try (RandomAccessFile f = new RandomAccessFile(path, "r"); FileChannel ch = f.getChannel()) {
            ByteBuffer bb = ByteBuffer.allocateDirect((int) ch.size()).order(ByteOrder.nativeOrder());
            while (bb.hasRemaining() && ch.read(bb) >= 0) { /* lecture complete */ }
            bb.flip();
            return bb.asFloatBuffer();
        }
    }

    private static void writeLongs(String path, long[] values) throws IOException {
        ByteBuffer bb = ByteBuffer.allocate(values.length * 8).order(ByteOrder.nativeOrder());
        bb.asLongBuffer().put(values);
        try (RandomAccessFile f = new RandomAccessFile(path, "rw")) {
            f.setLength(0);
            f.getChannel().write(bb);
        }
    }

    /** Segmentation : sortie = classe par pixel (int64, aplatie). */
    public static void runSegnet(LiteRTModel model, String inPath, String outPath) throws Exception {
        writeLongs(outPath, model.runInt(readFloats(inPath)));
    }

    /** Encodeur + decodeur : sortie = 6 x MAX_SEQ_LEN jetons (int64, aplatis ligne par ligne). */
    public static void runTransformer(Staff2Score model, String inPath, String outPath) throws Exception {
        long[][] tokens = model.run(readFloats(inPath));
        int n = tokens[0].length;
        long[] flat = new long[tokens.length * n];
        for (int i = 0; i < tokens.length; i++) System.arraycopy(tokens[i], 0, flat, i * n, n);
        writeLongs(outPath, flat);
    }
}
