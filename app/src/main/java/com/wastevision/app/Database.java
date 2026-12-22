package com.wastevision.app;
import android.content.*;
import android.database.Cursor;
import android.database.sqlite.*;
import java.util.*;

final class Database extends SQLiteOpenHelper {
    Database(Context c){super(c,"recognition.db",null,1);}
    public void onCreate(SQLiteDatabase db){db.execSQL("CREATE TABLE scans (id INTEGER PRIMARY KEY AUTOINCREMENT, time INTEGER NOT NULL, category TEXT NOT NULL, confidence REAL NOT NULL, source TEXT NOT NULL, suggestion TEXT NOT NULL, latency REAL NOT NULL)");}
    public void onUpgrade(SQLiteDatabase db,int old,int next){}
    void add(String category,double confidence,String source,String suggestion,double latency){
        ContentValues v=new ContentValues(); v.put("time",System.currentTimeMillis());v.put("category",category);v.put("confidence",confidence);v.put("source",source);v.put("suggestion",suggestion);v.put("latency",latency);getWritableDatabase().insertOrThrow("scans",null,v);
    }
    Cursor records(){return getReadableDatabase().rawQuery("SELECT time,category,confidence,source,suggestion,latency FROM scans ORDER BY id DESC LIMIT 200",null);}
    Map<String,Integer> statistics(){Map<String,Integer> result=new LinkedHashMap<>();try(Cursor c=getReadableDatabase().rawQuery("SELECT category,COUNT(*) FROM scans GROUP BY category ORDER BY COUNT(*) DESC",null)){while(c.moveToNext())result.put(c.getString(0),c.getInt(1));}return result;}
    void clear(){getWritableDatabase().delete("scans",null,null);}
}
