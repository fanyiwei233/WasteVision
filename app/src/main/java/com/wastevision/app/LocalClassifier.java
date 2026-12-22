package com.wastevision.app;

import android.content.Context;
import android.graphics.Bitmap;
import java.io.IOException;
import java.util.Arrays;

final class LocalClassifier {
    static final String MODEL="TinyCNN · 本地测试模型";
    static final String[] LABELS={"塑料","纸张","金属","玻璃","厨余","其他垃圾"};
    static final String[] ADVICE={
        "清空残液、清洗后，按当地规则投放可回收物；严重污染的塑料另行处理。",
        "保持干燥后投放可回收物；沾污纸巾、湿纸按当地规则另行处理。",
        "清空并保持清洁后投放可回收物；包裹尖锐边缘以免伤人。",
        "空玻璃容器通常可回收；破碎玻璃包裹并标识后按当地规则处理。",
        "去除塑料袋、餐具等异物后按当地规则投放厨余垃圾。",
        "先排查有害垃圾或特殊回收品，再按当地规则投放其他垃圾。"
    };
    static final class Result {
        final String name,suggestion;final float confidence;final double millis;final float[] probabilities;
        Result(int index,float[] probabilities,double millis){name=LABELS[index];confidence=probabilities[index];this.probabilities=probabilities;this.millis=millis;suggestion=ADVICE[index];}
    }
    final Context context;private TinyCnn network;
    LocalClassifier(Context c){context=c.getApplicationContext();}
    synchronized void load()throws IOException{
        if(network==null)network=new TinyCnn(context.getAssets().open("offline_model.wvcnn"));
    }
    synchronized Result predict(Bitmap source)throws IOException{
        load();
        long start=System.nanoTime();
        Bitmap image=Bitmap.createScaledBitmap(source,TinyCnn.SIZE,TinyCnn.SIZE,true);
        int[] pixels=new int[TinyCnn.SIZE*TinyCnn.SIZE];image.getPixels(pixels,0,TinyCnn.SIZE,0,0,TinyCnn.SIZE,TinyCnn.SIZE);
        if(image!=source)image.recycle();
        byte[] rgb=new byte[pixels.length*3];
        for(int i=0;i<pixels.length;i++){int c=pixels[i];rgb[3*i]=(byte)(c>>16);rgb[3*i+1]=(byte)(c>>8);rgb[3*i+2]=(byte)c;}
        float[] p=network.predict(rgb);int best=0;
        for(int i=1;i<p.length;i++)if(p[i]>p[best])best=i;
        return new Result(best,p,(System.nanoTime()-start)/1_000_000.0);
    }
}
