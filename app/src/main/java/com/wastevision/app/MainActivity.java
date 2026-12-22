package com.wastevision.app;

import android.Manifest;
import android.app.*;
import android.content.*;
import android.content.pm.PackageManager;
import android.database.Cursor;
import android.graphics.*;
import android.graphics.drawable.GradientDrawable;
import android.hardware.Camera;
import android.net.Uri;
import android.os.*;
import android.view.*;
import android.widget.*;
import org.json.*;
import java.io.*;
import java.text.SimpleDateFormat;
import java.util.*;
import java.util.concurrent.*;
import java.util.concurrent.atomic.AtomicBoolean;

@SuppressWarnings("deprecation")
public class MainActivity extends Activity {
    final int BG=0xffF1F6F3, INK=0xff18352A, GREEN=0xff16734C, MUTE=0xff566B60, WHITE=0xffffffff;
    LinearLayout root,body, resultCard; TextView status,label,confidence,advice,latency; ProgressBar bar;
    ImageView still; TextureView preview; FrameLayout media; Button liveButton; Camera camera; int cameraId=0;
    final Handler handler=new Handler(Looper.getMainLooper());
    final ExecutorService io=Executors.newSingleThreadExecutor();
    final AtomicBoolean busy=new AtomicBoolean(false);
    Database db; boolean live=false, destroyed=false; int generation=0; long lastSaved=0; String lastCategory="";
    String endpoint(){return getPreferences(MODE_PRIVATE).getString("endpoint","http://192.168.1.100:8000");}
    int dp(float v){return Math.round(v*getResources().getDisplayMetrics().density);}
    public void onCreate(Bundle b){super.onCreate(b);db=new Database(this);home();}
    GradientDrawable rounded(int color,int radius){GradientDrawable d=new GradientDrawable();d.setColor(color);d.setCornerRadius(dp(radius));return d;}
    TextView text(String t,int size,int color,boolean bold){TextView v=new TextView(this);v.setText(t);v.setTextSize(size);v.setTextColor(color);if(bold)v.setTypeface(null,Typeface.BOLD);return v;}
    LinearLayout column(){LinearLayout l=new LinearLayout(this);l.setOrientation(LinearLayout.VERTICAL);return l;}
    void gap(LinearLayout l,int h){l.addView(new View(this),new LinearLayout.LayoutParams(1,dp(h)));}
    void shell(String title,String subtitle){
        root=column();root.setBackgroundColor(BG);setContentView(root);
        LinearLayout header=column();header.setPadding(dp(20),dp(14),dp(20),dp(10));
        header.addView(text(title,27,INK,true));header.addView(text(subtitle,13,MUTE,false));root.addView(header);
        ScrollView scroll=new ScrollView(this);scroll.setFillViewport(true);body=column();body.setPadding(dp(20),dp(4),dp(20),dp(20));scroll.addView(body);root.addView(scroll,new LinearLayout.LayoutParams(-1,0,1));
        LinearLayout nav=new LinearLayout(this);nav.setPadding(dp(12),dp(6),dp(12),dp(10));nav.setBackgroundColor(WHITE);
        nav.addView(button("识别",false,()->home()),new LinearLayout.LayoutParams(0,dp(48),1));
        nav.addView(button("记录",false,()->history()),new LinearLayout.LayoutParams(0,dp(48),1));
        nav.addView(button("连接设置",false,()->settings()),new LinearLayout.LayoutParams(0,dp(48),1));root.addView(nav);
    }
    Button button(String s,boolean primary,Runnable action){Button b=new Button(this);b.setText(s);b.setAllCaps(false);b.setTextSize(14);b.setTextColor(primary?WHITE:GREEN);b.setBackground(rounded(primary?GREEN:0xffE3EEE8,12));b.setPadding(dp(8),0,dp(8),0);b.setOnClickListener(v->action.run());return b;}
    void action(LinearLayout l,String s,boolean p,Runnable r){l.addView(button(s,p,r),new LinearLayout.LayoutParams(-1,dp(48)));gap(l,10);}
    LinearLayout card(){LinearLayout l=column();l.setBackground(rounded(WHITE,18));l.setPadding(dp(16),dp(16),dp(16),dp(16));body.addView(l,new LinearLayout.LayoutParams(-1,-2));gap(body,12);return l;}
    void home(){
        stopLive();generation++;shell("WasteVision","生活垃圾 · 六类图像识别");
        LinearLayout c=card();c.addView(text("图像识别",18,INK,true));gap(c,8);
        c.addView(text("在局域网连接推理服务后，选择图片或开启摄像头。",14,MUTE,false));gap(c,10);
        media=new FrameLayout(this);media.setBackground(rounded(0xffE8F0EB,12));media.setClipToOutline(true);
        int mediaH=Math.min(300,Math.max(190,getResources().getConfiguration().screenHeightDp/3));
        c.addView(media,new LinearLayout.LayoutParams(-1,dp(mediaH)));
        still=new ImageView(this);still.setScaleType(ImageView.ScaleType.FIT_CENTER);media.addView(still,new FrameLayout.LayoutParams(-1,-1));
        TextView hint=text("选择一张垃圾照片",16,MUTE,true);hint.setGravity(Gravity.CENTER);media.addView(hint,new FrameLayout.LayoutParams(-1,-1));gap(c,12);
        action(c,"从相册选择并识别",true,()->{stopLive();Intent i=new Intent(Intent.ACTION_OPEN_DOCUMENT);i.setType("image/*");i.addCategory(Intent.CATEGORY_OPENABLE);startActivityForResult(i,101);});
        liveButton=button("开启摄像头实时识别",false,()->{if(live){stopLive();home();}else if(checkSelfPermission(Manifest.permission.CAMERA)!=PackageManager.PERMISSION_GRANTED){requestPermissions(new String[]{Manifest.permission.CAMERA},201);}else startLive();});
        c.addView(liveButton,new LinearLayout.LayoutParams(-1,dp(48)));
        resultCard=card();status=text("等待识别",14,MUTE,false);resultCard.addView(status);gap(resultCard,8);
        label=text("—",30,INK,true);resultCard.addView(label);
        confidence=text("置信度 —",15,GREEN,true);resultCard.addView(confidence);gap(resultCard,6);
        bar=new ProgressBar(this,null,android.R.attr.progressBarStyleHorizontal);bar.setMax(1000);bar.setProgress(0);resultCard.addView(bar,new LinearLayout.LayoutParams(-1,dp(8)));gap(resultCard,10);
        advice=text("投放建议将在识别成功后显示。",15,INK,false);resultCard.addView(advice);gap(resultCard,8);
        latency=text("",12,MUTE,false);resultCard.addView(latency);
    }
    void settings(){
        stopLive();generation++;shell("连接设置","配置 Python / ONNX 推理服务");
        LinearLayout c=card();c.addView(text("服务地址",18,INK,true));gap(c,6);
        EditText input=new EditText(this);input.setSingleLine(true);input.setText(endpoint());input.setTextSize(15);input.setInputType(android.text.InputType.TYPE_CLASS_TEXT|android.text.InputType.TYPE_TEXT_VARIATION_URI);c.addView(input);
        c.addView(text("示例：http://192.168.1.100:8000。手机和电脑需连接同一局域网，模拟器可用 http://10.0.2.2:8000。",13,MUTE,false));gap(c,12);
        TextView info=text("尚未测试连接",14,MUTE,false);
        action(c,"保存并测试连接",true,()->{
            try{String e=Api.normalize(input.getText().toString());getPreferences(MODE_PRIVATE).edit().putString("endpoint",e).apply();info.setText("正在检查服务…");
                io.execute(()->{try{JSONObject j=Api.health(e);runOnUiThread(()->info.setText(j.optBoolean("ready")?"服务正常 · 模型 "+j.optString("model"):"已连接，但未加载六分类模型： "+j.optString("detail")));}catch(Exception ex){runOnUiThread(()->info.setText("连接失败："+ex.getMessage()));}});
            }catch(Exception e){info.setText(e.getMessage());}
        });c.addView(info);gap(c,10);c.addView(text("隐私：图片仅在你点击识别或开启实时识别时发送到配置的服务。HTTP 仅建议用于可信局域网；公网应使用 HTTPS。",13,MUTE,false));
    }
    void history(){
        stopLive();generation++;shell("识别记录","仅保留类别、置信度、时间与投放建议");
        LinearLayout stat=card();Map<String,Integer> counts=db.statistics();int total=0;for(int n:counts.values())total+=n;
        stat.addView(text("累计 "+total+" 次",24,INK,true));gap(stat,8);
        for(Map.Entry<String,Integer> e:counts.entrySet()){stat.addView(text(e.getKey()+"  ·  "+e.getValue()+" 次",15,INK,false));ProgressBar p=new ProgressBar(this,null,android.R.attr.progressBarStyleHorizontal);p.setMax(Math.max(total,1));p.setProgress(e.getValue());stat.addView(p);}
        action(body,"清空历史",false,()->new AlertDialog.Builder(this).setTitle("清空所有本机记录？").setMessage("此操作不可撤销，不影响服务端模型。").setNegativeButton("取消",null).setPositiveButton("清空",(d,w)->{db.clear();history();}).show());
        try(Cursor cur=db.records()){if(cur.getCount()==0){card().addView(text("暂无识别记录",15,MUTE,false));}while(cur.moveToNext()){LinearLayout c=card();c.addView(text(cur.getString(1)+"  "+String.format(Locale.CHINA,"%.1f%%",100*cur.getDouble(2)),19,INK,true));
            c.addView(text(new SimpleDateFormat("yyyy-MM-dd HH:mm:ss",Locale.CHINA).format(new Date(cur.getLong(0)))+" · "+cur.getString(3)+" · "+String.format(Locale.CHINA,"%.0f ms",cur.getDouble(5)),12,MUTE,false));c.addView(text(cur.getString(4),14,INK,false));}}
    }
    protected void onActivityResult(int req,int result,Intent data){super.onActivityResult(req,result,data);if(req==101&&result==RESULT_OK&&data!=null&&data.getData()!=null){
        Uri uri=data.getData();home();try{
            Bitmap image;
            if(Build.VERSION.SDK_INT>=28){image=ImageDecoder.decodeBitmap(ImageDecoder.createSource(getContentResolver(),uri),(decoder,info,source)->{int max=Math.max(info.getSize().getWidth(),info.getSize().getHeight());if(max>1600)decoder.setTargetSampleSize((max+1599)/1600);decoder.setAllocator(ImageDecoder.ALLOCATOR_SOFTWARE);});}
            else{BitmapFactory.Options opt=new BitmapFactory.Options();opt.inJustDecodeBounds=true;try(InputStream f=getContentResolver().openInputStream(uri)){BitmapFactory.decodeStream(f,null,opt);}opt.inSampleSize=Math.max(1,Math.max(opt.outWidth,opt.outHeight)/1600);opt.inJustDecodeBounds=false;try(InputStream f=getContentResolver().openInputStream(uri)){image=BitmapFactory.decodeStream(f,null,opt);}}
            if(image==null)throw new IOException("格式不支持");media.removeAllViews();media.addView(still,new FrameLayout.LayoutParams(-1,-1));still.setImageBitmap(image);predict(image,"相册",false);
        }catch(Exception e){status.setText("打开图片失败："+e.getMessage());}}}
    public void onRequestPermissionsResult(int req,String[] p,int[] grants){super.onRequestPermissionsResult(req,p,grants);if(req==201&&grants.length>0&&grants[0]==PackageManager.PERMISSION_GRANTED&&liveButton!=null)startLive();else Toast.makeText(this,"未获摄像头权限，可继续使用相册",Toast.LENGTH_SHORT).show();}
    void startLive(){
        if(live)return;live=true;generation++;lastSaved=0;lastCategory="";liveButton.setText("停止实时识别");status.setText("正在开启摄像头…");preview=new TextureView(this);media.removeAllViews();media.addView(preview,new FrameLayout.LayoutParams(-1,-1));
        preview.setSurfaceTextureListener(new TextureView.SurfaceTextureListener(){
            public void onSurfaceTextureAvailable(SurfaceTexture s,int w,int h){if(!live)return;try{
                Camera.CameraInfo info=new Camera.CameraInfo();cameraId=0;
                for(int i=0;i<Camera.getNumberOfCameras();i++){Camera.getCameraInfo(i,info);if(info.facing==Camera.CameraInfo.CAMERA_FACING_BACK){cameraId=i;break;}}
                Camera.getCameraInfo(cameraId,info);camera=Camera.open(cameraId);
                int rot=getWindowManager().getDefaultDisplay().getRotation();int deg=rot==Surface.ROTATION_90?90:rot==Surface.ROTATION_180?180:rot==Surface.ROTATION_270?270:0;
                int orientation=info.facing==Camera.CameraInfo.CAMERA_FACING_FRONT?(360-(info.orientation+deg)%360)%360:(info.orientation-deg+360)%360;
                camera.setDisplayOrientation(orientation);
                Camera.Parameters params=camera.getParameters();if(params.getSupportedFocusModes().contains(Camera.Parameters.FOCUS_MODE_CONTINUOUS_VIDEO))params.setFocusMode(Camera.Parameters.FOCUS_MODE_CONTINUOUS_VIDEO);camera.setParameters(params);
                camera.setPreviewTexture(s);camera.startPreview();status.setText("实时识别已开启");handler.postDelayed(tick,500);
            }catch(Exception e){stopLive();status.setText("摄像头启动失败："+e.getMessage());liveButton.setText("开启摄像头实时识别");}}
            public void onSurfaceTextureSizeChanged(SurfaceTexture s,int w,int h){}
            public boolean onSurfaceTextureDestroyed(SurfaceTexture s){releaseCamera();return true;}
            public void onSurfaceTextureUpdated(SurfaceTexture s){}
        });
    }
    final Runnable tick=new Runnable(){public void run(){if(!live||destroyed)return;if(!busy.get()&&preview!=null&&preview.isAvailable()){Bitmap frame=preview.getBitmap(480,480);if(frame!=null)predict(frame,"实时摄像头",true);}if(live)handler.postDelayed(this,1200);}};
    void releaseCamera(){if(camera!=null){try{camera.stopPreview();}catch(Exception ignored){}camera.release();camera=null;}}
    void stopLive(){live=false;handler.removeCallbacks(tick);releaseCamera();}
    void predict(Bitmap image,String source,boolean auto){
        if(!busy.compareAndSet(false,true)){if(auto)image.recycle();else status.setText("上一次请求尚未结束，请重新选择图片。");return;}
        final int g=generation; final String server=endpoint(); status.setText("正在识别…");
        io.execute(()->{
            try{
                JSONObject j=Api.predict(server,image);String name=j.getString("category"),suggestion=j.getString("suggestion");double p=j.getDouble("confidence"),ms=j.getDouble("inference_ms");boolean uncertain=j.optBoolean("uncertain");
                if(!Double.isFinite(p)||p<0||p>1)throw new IOException("无效置信度");
                runOnUiThread(()->{
                    if(destroyed||g!=generation||(auto&&!live))return;
                    status.setText(uncertain?"置信度偏低 · 建议复核":"识别完成");label.setText(name);confidence.setText(String.format(Locale.CHINA,"置信度 %.1f%%",p*100));bar.setProgress((int)(p*1000));advice.setText(suggestion);latency.setText(String.format(Locale.CHINA,"推理 %.1f ms · %s",ms,j.optString("model","模型")));
                    long now=System.currentTimeMillis();if(!auto||!name.equals(lastCategory)||now-lastSaved>=10000){db.add(name,p,source,suggestion,ms);lastSaved=now;lastCategory=name;}
                });
            }catch(Exception e){runOnUiThread(()->{if(!destroyed&&generation==g){status.setText("识别失败 · "+e.getMessage());label.setText("—");confidence.setText("置信度 —");bar.setProgress(0);advice.setText("请检查连接设置、模型权重或图片格式。");latency.setText("");}});}
            finally{if(auto)image.recycle();busy.set(false);}
        });
    }
    protected void onPause(){super.onPause();if(live){stopLive();generation++;if(liveButton!=null)liveButton.setText("开启摄像头实时识别");}}
    protected void onDestroy(){destroyed=true;stopLive();io.shutdownNow();db.close();super.onDestroy();}
}
