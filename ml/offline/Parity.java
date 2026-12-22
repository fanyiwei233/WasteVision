import com.wastevision.app.TinyCnn;
import java.io.*;
/** Compare Java implementation against actual held-out PyTorch probabilities. */
public class Parity {
    public static void main(String[] args)throws Exception{
        TinyCnn m=new TinyCnn(new FileInputStream(args[0]));
        try(DataInputStream in=new DataInputStream(new BufferedInputStream(new FileInputStream(args[1])))){
            int n=in.readInt();double max=0;int same=0;
            for(int i=0;i<n;i++){
                byte[] rgb=new byte[64*64*3];in.readFully(rgb);float[] p=m.predict(rgb);int a=0,b=0;float best=-1;
                for(int k=0;k<6;k++){float expected=in.readFloat();max=Math.max(max,Math.abs(p[k]-expected));if(p[k]>p[a])a=k;if(expected>best){best=expected;b=k;}}
                if(a==b)same++;
            }
            System.out.printf("PyTorch/Java parity: %d/%d, max absolute probability error %.8f%n",same,n,max);
            if(same!=n||max>0.0001)throw new AssertionError("Inference mismatch");
        }
    }
}
