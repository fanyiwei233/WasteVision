package com.wastevision.app;

import java.io.BufferedInputStream;
import java.io.DataInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;

/**
 * On-device float32 CNN. Input pixels are RGB uint8 interleaved, converted to
 * CHW [-1,1]. Conv-BN layers are folded offline. All inference is Java CPU.
 */
public final class TinyCnn {
    public static final int SIZE=64;
    private final Conv[] layers=new Conv[4];
    private final float[] fcW,fcB,headW,headB;
    private static float[] read(DataInputStream in,int n)throws IOException{
        float[] a=new float[n];
        for(int i=0;i<n;i++){a[i]=in.readFloat();if(!Float.isFinite(a[i]))throw new IOException("Non-finite model weight");}
        return a;
    }
    public TinyCnn(InputStream stream)throws IOException{
        try(DataInputStream in=new DataInputStream(new BufferedInputStream(stream))){
            byte[] magic=new byte[8];in.readFully(magic);
            if(!"WVCNN001".equals(new String(magic,StandardCharsets.US_ASCII)))throw new IOException("Unsupported model format");
            int[] channels={3,16,24,40,64};
            for(int i=0;i<4;i++)layers[i]=new Conv(channels[i],channels[i+1],read(in,channels[i]*channels[i+1]*9),read(in,channels[i+1]));
            fcW=read(in,96*1024);fcB=read(in,96);headW=read(in,6*96);headB=read(in,6);
            if(in.read()!=-1)throw new IOException("Unexpected model bytes");
        }
    }
    public float[] predict(byte[] rgb){
        if(rgb.length!=SIZE*SIZE*3)throw new IllegalArgumentException("Expected 64x64 RGB");
        float[] a=new float[rgb.length];int area=SIZE*SIZE;
        for(int i=0;i<area;i++){for(int c=0;c<3;c++)a[c*area+i]=(rgb[3*i+c]&255)*(2f/255f)-1f;}
        int size=SIZE;
        for(Conv l:layers){a=l.forward(a,size);size/=2;}
        a=dense(a,fcW,fcB,true);a=dense(a,headW,headB,false);
        float max=-Float.MAX_VALUE;for(float v:a){if(!Float.isFinite(v))throw new IllegalStateException("Invalid model output");max=Math.max(max,v);}
        double sum=0;for(int i=0;i<a.length;i++){a[i]=(float)Math.exp(a[i]-max);sum+=a[i];}
        for(int i=0;i<a.length;i++)a[i]/=(float)sum;
        return a;
    }
    static float[] dense(float[] a,float[] w,float[] b,boolean relu){
        float[] out=new float[b.length];
        for(int o=0;o<out.length;o++){float s=b[o];int start=o*a.length;for(int i=0;i<a.length;i++)s+=w[start+i]*a[i];out[o]=relu?Math.max(0,s):s;}
        return out;
    }
    static final class Conv{
        final int inC,outC;final float[] w,b;
        Conv(int i,int o,float[] w,float[] b){inC=i;outC=o;this.w=w;this.b=b;}
        float[] forward(float[] a,int size){
            int next=size/2,area=size*size,outArea=next*next;
            float[] out=new float[outC*outArea];
            for(int o=0;o<outC;o++){
                for(int y=0;y<next;y++)for(int x=0;x<next;x++){
                    float s=b[o];int startY=2*y-1,startX=2*x-1;
                    for(int i=0;i<inC;i++){
                        int wBase=(o*inC+i)*9,inBase=i*area;
                        for(int k=0;k<3;k++){int yy=startY+k;if(yy<0||yy>=size)continue;int row=inBase+yy*size;
                            for(int j=0;j<3;j++){int xx=startX+j;if(xx>=0&&xx<size)s+=a[row+xx]*w[wBase+k*3+j];}
                        }
                    }
                    out[o*outArea+y*next+x]=Math.max(0,s);
                }
            }
            return out;
        }
    }
}
