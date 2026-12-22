package com.wastevision.app;
import android.graphics.Bitmap;
import org.json.JSONObject;
import java.io.*;
import java.net.*;
import java.nio.charset.StandardCharsets;

final class Api {
    static String normalize(String endpoint) throws Exception{
        String e=endpoint.trim().replaceAll("/+$","");
        URI uri=new URI(e);
        if(uri.getHost()==null||(!"http".equals(uri.getScheme())&&!"https".equals(uri.getScheme()))||uri.getUserInfo()!=null||uri.getQuery()!=null||uri.getFragment()!=null)
            throw new IOException("请输入有效的 HTTP/HTTPS 服务地址");
        return e;
    }
    static JSONObject health(String endpoint)throws Exception{return request(normalize(endpoint)+"/health",null);}
    static JSONObject predict(String endpoint,Bitmap image)throws Exception{
        int w=image.getWidth(),h=image.getHeight(); float s=Math.min(1f,1024f/Math.max(w,h));
        Bitmap resized=s<1?Bitmap.createScaledBitmap(image,Math.max(1,Math.round(w*s)),Math.max(1,Math.round(h*s)),true):image;
        ByteArrayOutputStream out=new ByteArrayOutputStream();
        if(!resized.compress(Bitmap.CompressFormat.JPEG,90,out))throw new IOException("无法编码图片");
        if(resized!=image)resized.recycle();
        return request(normalize(endpoint)+"/predict",out.toByteArray());
    }
    static JSONObject request(String url,byte[] bytes)throws Exception{
        HttpURLConnection conn=(HttpURLConnection)new URL(url).openConnection();
        conn.setConnectTimeout(5000);conn.setReadTimeout(25000);
        conn.setRequestProperty("Accept","application/json");
        try{
            if(bytes!=null){conn.setRequestMethod("POST");conn.setDoOutput(true);conn.setRequestProperty("Content-Type","image/jpeg");conn.setFixedLengthStreamingMode(bytes.length);try(OutputStream out=conn.getOutputStream()){out.write(bytes);}}
            int code=conn.getResponseCode();
            InputStream in=code>=200&&code<300?conn.getInputStream():conn.getErrorStream();
            ByteArrayOutputStream buffer=new ByteArrayOutputStream();
            if(in!=null){try(InputStream stream=in){byte[] b=new byte[4096];int n;while((n=stream.read(b))!=-1){buffer.write(b,0,n);if(buffer.size()>1024*1024)throw new IOException("服务返回数据过大");}}}
            String body=buffer.toString(StandardCharsets.UTF_8.name());
            if(code<200||code>=300){String msg=body;try{msg=new JSONObject(body).optString("detail",body);}catch(Exception ignored){}throw new IOException("HTTP "+code+": "+msg);}
            return new JSONObject(body);
        }finally{conn.disconnect();}
    }
}
